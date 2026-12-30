// Coupled fraction / level set. The fraction is transported conservatively.
// The signed distance is a separate reconstruction for curvature and meshing.
__global__ void initializeLiquid(Q *a, float *c) {
    ID;
    c[i] = frac(a[i].w);
}

// Integral of a monotone tanh profile over the low end of the donor cell.
// Choose the translation from its known cell average, without root finding.
D float lowEnd(float c, float l, float k) {
    return log1pf(expm1f(k * c) * (expm1f(k * l) / expm1f(k))) / k;
}

template <int axis> D int adjacent(int i, int step) {
    constexpr int stride = axis == 0 ? 1 : axis == 1 ? P : X;
    constexpr int width = axis == 1 ? Y : X;
    int j = (i / stride) % width + step;
    return i + stride * (step + (j < 0 ? width : j >= width ? -width : 0));
}

// Each face is evaluated once and used with opposite signs by its neighbours.
// Keep one compression indicator for all three Weymouth-Yue sweeps.
template <int axis>
__global__ void faces(float *c, V *normal, float *vel, float2 *flow, unsigned char *marker,
                      bool first, float scale) {
    ID;
    if (first)
        marker[i] = c[i] > .5f;
    int r = adjacent<axis>(i, 1);
    float u = .5f * scale * (vel[i] + vel[r]);
    int donor = u >= 0 ? i : r;
    float f = c[donor];
    float l = fabsf(u);
    float swept = f * l;
    if (f > 0 && f < 1) {
        V n = normal[donor];
        float g = axis == 0 ? n.x : axis == 1 ? n.y : n.z;
        float k = 2.7f * fabsf(g);
        if (k > 1e-3f)
            swept = g * u > 0 ? lowEnd(f, l, k) : f - lowEnd(f, 1 - l, k);
        swept = fmaxf(fmaxf(0, f + l - 1), fminf(fminf(f, l), swept));
    }
    flow[i] = {copysignf(swept, u), u};
}
template <int axis> __global__ void balance(float *c, float2 *flow, unsigned char *marker) {
    ID;
    // No periodic liquid interface between the bottom padding and the sky.
    if (axis == 1 && (i < P || i >= L - P))
        return;
    float2 a = flow[adjacent<axis>(i, -1)], b = flow[i];
    float delta = marker[i] ? (a.x - a.y) - (b.x - b.y) : a.x - b.x;
    c[i] = __saturatef(c[i] + delta);
}

// Column cut cells at the flat end of the pole. Sweep any displaced
// fraction down to the first available capacity, retaining liquid locally.
__global__ void excludeMetal(float *c, float *overflow) {
    ID;
    if (i >= P)
        return;
    overflow[i] = 0;
    if (solid(i % X, Y - 1, i / X) <= 0)
        return;
    float displaced = 0;
    for (int j = i + L - P; j >= 0; j -= P) {
        float capacity = __saturatef(.5f + (tip.y - yy(j / P)) / dx);
        float f = c[j] + displaced;
        c[j] = fminf(capacity, f);
        displaced = f - c[j];
        if (capacity == 1)
            break;
    }
    overflow[i] = displaced;
}

// The first full layer can itself be occupied. Resolve lateral displacement
// into the closest available ring below the face. Atomic reservation prevents
// adjacent columns from filling the same free space twice.
__global__ void squeeze(float *c, float *overflow) {
    ID;
    if (i >= P || !overflow[i])
        return;
    float left = overflow[i];
    int layer = int((tip.y + 7) / dx) - 1;
    for (int r = 1; r < X / 2 && left > 0; ++r) {
        for (int j = -r; j < r && left > 0; ++j) {
            for (int k = 0; k < 4 && left > 0; ++k) {
                int x = i % X + (k == 0 ? j : k == 1 ? r : k == 2 ? -j : -r);
                int z = i / X + (k == 0 ? -r : k == 1 ? j : k == 2 ? r : -j);
                int idx = layer * P + ((z + Z) % Z) * X + (x + X) % X;
                int *p = (int *)(c + idx);
                int old = atomicCAS(p, 0, 0);
                while (__int_as_float(old) < 1) {
                    float f = __int_as_float(old);
                    float added = fminf(1 - f, left);
                    int seen = atomicCAS(p, old, __float_as_int(f + added));
                    if (seen == old) {
                        left -= added;
                        break;
                    }
                    old = seen;
                }
            }
        }
    }
    overflow[i] = left;
}
// Alternate the immersed no-slip constraint and the incompressible
// projection. Do not apply viscosity more than once in the same step.
__global__ void constrainWall(float *v) {
    XYZ;
    V u = read(v, i);
    write(v, i, entrain(u, x, y, z));
}

__global__ void reconcile(Q *state, float *c) {
    XYZ;
    if (y < 2 || y >= Y - 2 || solid(x, y, z) > 0)
        return;
    float s = state[i].w;
    // Feed local fill error back to the level set. Smoothly taper off in the
    // bulk so the reinitialization stencil can extend distances there.
    float target = c[i];
    if (solid(x, Y - 1, z) > 0) {
        // In an intersected cell the transported fraction is per whole
        // cell, while the fluid level set extends into the metal.
        target = __saturatef(target / __saturatef(.5f + (tip.y - yy(y)) / dx));
    }
    float weight = __saturatef(2.5f - fabsf(s));
    state[i].w = s + .26f * (frac(s) - target) * weight;
}

__global__ void fractionStats(float *c, float *diag) {
    ID;
    if (i >= P)
        return;
    float sum = 0, high = 0;
    for (int j = i; j < L; j += P) {
        float f = c[j];
        sum += f - (yy(j / P) < 0 ? 1.f : 0.f);
        if (yy(j / P) > 8)
            high += f;
    }
    atomicAdd(diag + 6, sum);
    atomicAdd(diag + 7, high);
}

struct Transport {
    float *liquid;
    float2 *flow;
    unsigned char *marker;
    float scale;

    template <int axis> void sweep(V *n, float *vel, bool first = false) {
        RUN(faces<axis>, liquid, n, vel + axis * L, flow, marker, first, scale);
        RUN(balance<axis>, liquid, flow, marker);
    }
    void advance(V *n, float *work, Q *state, bool reverse) {
        if (reverse) {
            sweep<2>(n, work, true);
            sweep<1>(n, work);
            sweep<0>(n, work);
        } else {
            sweep<0>(n, work, true);
            sweep<1>(n, work);
            sweep<2>(n, work);
        }
        excludeMetal<<<(P + 255) / 256, 256>>>(liquid, (float *)flow);
        squeeze<<<(P + 255) / 256, 256>>>(liquid, (float *)flow);
        RUN(reconcile, state, liquid);
    }
};
