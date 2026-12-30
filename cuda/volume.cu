// Periodic spectral magnetostatics and projected incompressible flow.
// x,z horizontal, y vertical. Distances in mm, time in s, pressures in Pa,
// fields in kA/m. State.w is signed distance in cells, negative in liquid.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cuda_runtime.h>
#include <cufft.h>
#include <vector>
#ifndef WIDTH
#define WIDTH 96
#endif
#ifndef SPAN_MM
#define SPAN_MM 32
#endif
#ifdef FISHING
constexpr int heightMM = 24;
#else
constexpr int heightMM = 16;
#endif
constexpr int X = WIDTH, Y = X * heightMM / SPAN_MM, Z = X, P = X * Z, L = P * Y, K = X / 2 + 1,
              S = K * Z * Y;
static_assert(L % 256 == 0 && X >= 64 && X % 16 == 0);
constexpr float dx = float(SPAN_MM) / X, pi = 3.14159265f, mu = 1.25663706f;
constexpr float rho = 1236.f, nu = 120000.f / rho;
constexpr float referenceTension = 30.57f;
__constant__ float sigma = referenceTension; // mN/m
constexpr float ms = 28.7f, chi = 1.2023f, tau = 3 * chi / ms;
#define D __device__ __forceinline__
#define CHECK(a)                                                                                     \
    do {                                                                                             \
        int err = (int)(a);                                                                          \
        if (err) {                                                                                   \
            fprintf(stderr, "GPU error %d at %d\n", err, __LINE__);                                  \
            exit(2);                                                                                 \
        }                                                                                            \
    } while (0)
#define ID int i = blockIdx.x * blockDim.x + threadIdx.x
#define XYZ                                                                                          \
    ID;                                                                                              \
    int x = i % X, z = i / X % Z, y = i / P
#define RUN(f, ...) f<<<(L + 255) / 256, 256>>>(__VA_ARGS__)
using V = float3;
using Q = float4;
D V operator+(V a, V b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
D V operator-(V a, V b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
D V operator*(V a, float b) { return {a.x * b, a.y * b, a.z * b}; }
D float dot(V a, V b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
D V xyz(Q a) { return {a.x, a.y, a.z}; }
D Q join(V a, float w) { return {a.x, a.y, a.z, w}; }
D V read(float *v, int i) { return {v[i], v[i + L], v[i + 2 * L]}; }
D void write(float *v, int i, V a) {
    v[i] = a.x;
    v[i + L] = a.y;
    v[i + 2 * L] = a.z;
}
D float yy(int y) { return (y + .5f) * dx - 7; }
D float frac(float s) {
    float a = __saturatef(.5f - s / 3);
    return a * a * (3 - 2 * a);
}
D V norm(V a) { return a * rsqrtf(dot(a, a) + 1e-12f); }
D float slope(float h) {
    float a = tau * h;
    return a < .04f ? chi * (1 - a * a / 15) : ms * (1 / tanhf(a) - 1 / a) / h;
}
D float potential(float h) {
    float a = tau * h;
    return a < .04f ? mu * .5f * chi * h * h : mu * ms / tau * logf(sinhf(a) / a);
}
__global__ void init(Q *state, const float *disturbance) {
    ID;
    int y = i / P;
    float h = disturbance ? disturbance[i % P] : 0.f;
    state[i] = {0, 0, 0, (yy(y) - h) / dx};
}
// Project onto longitudinal (magnetic) or transverse (velocity) modes.
// Nyquist derivatives vanish for a real collocated grid. A uniform slab
// has a demagnetization factor of 1 for the vertical zero mode.
__global__ void project(float2 *a, float dt, bool magnetic) {
    ID;
    if (i >= S)
        return;
    int x = i % K, z = i / K % Z, y = i / (K * Z);
    V k = {(float)x, (float)(y > Y / 2 ? y - Y : y), (float)(z > Z / 2 ? z - Z : z)};
    k.y *= float(SPAN_MM) / heightMM;
    float k2 = dot(k, k) * (2 * pi / SPAN_MM) * (2 * pi / SPAN_MM);
#ifdef CONSERVATIVE
    // Symbol of the divergence of arithmetic face velocities.
    if (!magnetic)
        k = {sinf(2 * pi * x / X), sinf(2 * pi * y / Y), sinf(2 * pi * z / Z)};
#endif
    if (x == X / 2)
        k.x = 0;
    if (z == Z / 2)
        k.z = 0;
    if (y == Y / 2)
        k.y = 0;
    if (x == 0 && z == 0)
        k.y = 1;
    V b = {a[i].x, a[S + i].x, a[2 * S + i].x}, c = {a[i].y, a[S + i].y, a[2 * S + i].y};
    float inv = 1 / fmaxf(1, dot(k, k));
#ifdef CONSERVATIVE
    if (!magnetic)
        inv = 1 / fmaxf(1e-12f, dot(k, k));
#endif
    V u = k * (-dot(k, b) * inv), v = k * (-dot(k, c) * inv);
    float f = 1.f / L;
    if (!magnetic) {
        u = u + b;
        v = v + c;
        f /= 1 + dt * nu * k2;
    }
    a[i] = {u.x * f, v.x * f};
    a[i + S] = {u.y * f, v.y * f};
    a[i + 2 * S] = {u.z * f, v.z * f};
}
// Sources are vertical point dipoles. Each strength is the signed field
// in kA/m at the original free surface directly above that source.
constexpr int maxPoles = 12;
#ifdef LOWER_MAGNET
#include "lower_magnet.cuh"
#endif
struct Driver {
#ifdef LOWER_MAGNET
    LowerAssembly lower;
#endif
    float bias;
    float4 poles[maxPoles];
    int count;
};
#ifdef FISHING
#include "probe.cuh"
#ifdef CONSERVATIVE
#include "transport.cuh"
#endif
#endif
__global__ void setup(Q *a, V *ext, float *fill, Driver driver, float offset) {
    XYZ;
#ifdef LOWER_MAGNET
    V h = driver.lower.field((x + .5f) * dx - .5f * SPAN_MM, yy(y), (z + .5f) * dx - .5f * SPAN_MM);
#else
    V h = {0, driver.bias, 0};
#endif
    for (int j = 0; j < driver.count; j++) {
        float4 q = driver.poles[j];
        V d = {(x + .5f) * dx - .5f * SPAN_MM - q.x, yy(y) + q.z,
               (z + .5f) * dx - .5f * SPAN_MM - q.y};
#ifdef FISHING
        // Negative depth stores a pole offset behind the moving pole face.
        if (q.z < 0) {
            d.x -= tip.x;
            d.y = q.z - fabsf(yy(y) - tip.y);
            d.z -= tip.z;
            q.w = -q.w;
        }
#endif
        float inv = 1 / dot(d, d);
        float m = .5f * q.w * q.z * q.z * q.z * inv * sqrtf(inv);
        h = h + d * (3 * m * d.y * inv);
        h.y -= m;
    }
    ext[i] = h;
    float s = a[i].w - offset;
    a[i].w = s;
#ifdef FISHING
    s = fmaxf(s, solid(x, y, z));
#endif
    fill[i] = frac(s) * frac((-4 - yy(y)) / dx);
}
__global__ void geometry(Q *a, V *n) {
    XYZ;
    if (y == 0 || y == Y - 1) {
        n[i] = {0, 1, 0};
        return;
    }
    int xp = x == X - 1 ? 1 - X : 1, xm = x == 0 ? X - 1 : -1, zp = z == Z - 1 ? X - P : X,
        zm = z == 0 ? P - X : -X;
    n[i] = norm({a[i + xp].w - a[i + xm].w, a[i + P].w - a[i - P].w, a[i + zp].w - a[i + zm].w});
}
// Solve H = Hext - grad laplacian^-1 div M(H) by relaxed Picard iteration.
__global__ void polarize(V *ext, V *ind, float *fill, float *work, bool flat) {
    ID;
    V h = ext[i] + ind[i];
    // Optional fixed flat slab is a control for the regression test only.
    float y = yy(i / P);
    float c = flat ? frac(y / dx) * frac((-4 - y) / dx) : fill[i];
    write(work, i, h * (c * slope(sqrtf(dot(h, h)))));
}
__global__ void relax(V *ind, float *work) {
    ID;
    ind[i] = ind[i] * .42f + read(work, i) * .58f;
}
D Q lerp4(Q a, Q b, float u) {
    return {a.x + u * (b.x - a.x), a.y + u * (b.y - a.y), a.z + u * (b.z - a.z),
            a.w + u * (b.w - a.w)};
}
D Q sample(Q *a, int x, int y, int z, V o) {
    float px = x + o.x, py = fminf(Y - 1.001f, fmaxf(0, y + o.y)), pz = z + o.z;
    int ix = (int)floorf(px), iy = (int)floorf(py), iz = (int)floorf(pz);
    float u = px - ix, v = py - iy, w = pz - iz;
    ix = (ix + X) % X;
    iz = (iz + Z) % Z;
    int i = iy * P + iz * X + ix, j = i + (ix == X - 1 ? 1 - X : 1), p = iz == Z - 1 ? X - P : X;
    return lerp4(lerp4(lerp4(a[i], a[j], u), lerp4(a[i + p], a[j + p], u), w),
                 lerp4(lerp4(a[i + P], a[j + P], u), lerp4(a[i + P + p], a[j + P + p], u), w), v);
}
__global__ void advect(Q *a, Q *b, float dt) {
    XYZ;
    b[i] = sample(a, x, y, z, xyz(a[i]) * (-dt / dx));
}
// Interfacial pressure from the fluid-side H and normal magnetization,
// reconstructed from continuous Bn and Ht across the diffuse interface.
D float traction(V h, V n, float fill) {
    float hn = dot(h, n);
    V t = h - n * hn;
    float bn = hn * (1 + fill * slope(sqrtf(dot(h, h))));
    float tt = dot(t, t), u = bn / (1 + chi);
#pragma unroll
    for (int j = 0; j < 3; ++j)
        u = bn / (1 + slope(sqrtf(tt + u * u)));
    return potential(sqrtf(tt + u * u)) + .5f * mu * (bn - u) * (bn - u);
}
__global__ void force(Q *a, Q *b, V *ext, V *ind, float *fill, V *n, float *work, float dt,
                      float base, bool flat, const float *liquid) {
    XYZ;
    float h = yy(y);
    if (h <= -4 || y >= Y - 1) {
        write(work, i, {0, 0, 0});
        return;
    }
    V u = xyz(b[i]);
#ifdef CONSERVATIVE
    // Buoyancy relative to a hydrostatic resting slab. Apply to the actual
    // transported liquid including fragments lacking a zero crossing.
    u.y -= 9810.f * dt * (liquid[i] - frac(h / dx));
#endif
    if (fabsf(a[i].w) < 2.5f
#ifdef FISHING
        && solid(x, y, z) < 0
#endif
    ) {
        int xp = x == X - 1 ? 1 - X : 1, xm = x == 0 ? X - 1 : -1, zp = z == Z - 1 ? X - P : X,
            zm = z == 0 ? P - X : -X;
        float curv =
            (n[i + xp].x - n[i + xm].x + n[i + P].y - n[i - P].y + n[i + zp].z - n[i + zm].z) *
            (.5f / dx);
        float pm = traction(ext[i] + ind[i], n[i], fill[i]);
        if (flat) {
            // In the one-way control, sample the imposed pressure at
            // the original surface. Both Bn and Ht use the flat geometry.
            constexpr int layer = 7 * X / SPAN_MM;
            int j = i % P + layer * P;
            V up = {0, 1, 0};
            pm = .5f * (traction(ext[j] + ind[j], up, frac(yy(layer) / dx)) +
                        traction(ext[j - P] + ind[j - P], up, frac(yy(layer - 1) / dx)));
        }
        float p = pm - base - sigma * curv;
#ifndef CONSERVATIVE
        p -= 9.81f * rho * .001f * h;
#endif
        V grad = {fill[i + xm] - fill[i + xp], fill[i - P] - fill[i + P],
                  fill[i + zm] - fill[i + zp]};
        u = u + grad * (p * dt * 5e5f / (rho * dx));
    }
#ifdef FISHING
    u = entrain(u, x, y, z);
#endif
    write(work, i, u);
}

// MacCormack correction for transport of the free boundary.
__global__ void correct(Q *a, Q *b, Q *dest, float *work, float dt) {
    XYZ;
    V u = read(work, i);
    float back = sample(b, x, y, z, xyz(a[i]) * (dt / dx)).w;
    float s = b[i].w + .5f * (a[i].w - back);
    if (y < 2 || y >= Y - 2)
        s = yy(y) / dx;
#ifdef FISHING
#ifndef CONSERVATIVE
    u = entrain(u, x, y, z);
#endif
    // Limit backtrace corrections near sharp gradients along the moving wall.
    if (fabsf(b[i].w) > 2.f || fabsf(s - b[i].w) > .55f)
        s = b[i].w;
    // Extend the contact line into the wall for the zero normal derivative stencil.
    if (solid(x, y, z) > 0) {
        int j = min(y - 1, int((tip.y + 7) / dx - .5f));
        float ghost = b[i + (j - y) * P].w;
#ifdef CONSERVATIVE
        // Assumed 60 degree equilibrium contact angle measured in liquid.
        ghost -= .5f * fminf(2.f, float(y - j));
#endif
        s = ghost + fmaxf(0.f, (yy(y) - tip.y) / dx - 2);
    }
    s = fmaxf(-6.f, fminf(6.f, s));
#endif
    dest[i] = join(u, s);
}
D float mm(float a, float b) { return a * b <= 0 ? 0 : copysignf(fminf(fabsf(a), fabsf(b)), a); }
D float god(Q *f, int k, float s, int x, int width) {
    int left = x == 0 ? width - 1 : -1, right = x == width - 1 ? 1 - width : 1;
    int ll = x < 2 ? width - 2 : -2, rr = x >= width - 2 ? 2 - width : 2;
    float d = f[0].w, l = f[left * k].w, r = f[right * k].w;
    float mid = l + r - 2 * d;
    float a = fmaxf(0, s * (d - l + .5f * mm(mid, f[ll * k].w + d - 2 * l)));
    float b = fminf(0, s * (r - d - .5f * mm(mid, f[rr * k].w + d - 2 * r)));
    return fmaxf(a * a, b * b);
}
__global__ void reinit(Q *a, Q *b) {
    XYZ;
    Q v = a[i];
    float h = v.w;
    if (y >= 2 && y < Y - 2) {
        float s = copysignf(1, h);
        float length =
            sqrtf(god(a + i, 1, s, x, X) + god(a + i, P, s, y, Y) + god(a + i, X, s, z, Z));
        v.w += .3f * h * rsqrtf(1 + h * h) * (1 - length);
    }
    // Fourth-order dissipation suppresses the odd-even mode of the
    // collocated curvature stencil without damping a constant slope.
    if (y >= 2 && y < Y - 2) {
        int xp = x == X - 1 ? 1 - X : 1, xm = x == 0 ? X - 1 : -1, zp = z == Z - 1 ? X - P : X,
            zm = z == 0 ? P - X : -X;
        float u = a[i + xp].w + a[i + xm].w + a[i + zp].w + a[i + zm].w + a[i + P].w + a[i - P].w;
        float w = a[i + (x >= X - 2 ? 2 - X : 2)].w + a[i + (x < 2 ? X - 2 : -2)].w +
                  a[i + (z >= Z - 2 ? 2 * X - P : 2 * X)].w + a[i + (z < 2 ? P - 2 * X : -2 * X)].w +
                  a[i + 2 * P].w + a[i - 2 * P].w;
        v.w -= .013f * (w - 4 * u + 18 * h);
    }
    b[i] = v;
}
__global__ void stats(Q *a, float *work, V *ind, float *diag, short *packed) {
    ID;
    int x = i % X, y = i / P;
    float s = a[i].w;
#ifdef FISHING
    s = fmaxf(s, solid(x, y, i / X % Z));
#endif
    packed[i] = (short)(fmaxf(-32000, fminf(32000, s * 1024)));
    if (!isfinite(s + dot(xyz(a[i]), xyz(a[i]))))
        atomicAdd(diag + 4, 1);
    if (y == 0) {
        float mass = 0, top = -10, speed = 0, swirl = 0, res = 0;
        for (int j = i; j < L; j += P) {
            float lower = a[j].w, upper = j + P < L ? a[j + P].w : 1;
#ifdef FISHING
            lower = fmaxf(lower, solid(x, j / P, i / X));
            upper = fmaxf(upper, solid(x, j / P + 1, i / X));
#endif
            mass += frac(lower);
            if (j + P < L && lower <= 0 && upper > 0)
                top = yy(j / P) + dx * lower / (lower - upper);
            V u = xyz(a[j]);
            speed = fmaxf(speed, dot(u, u));
            V delta = ind[j] - read(work, j);
            res = fmaxf(res, dot(delta, delta));
            if (j >= P && j + P < L && x > 0 && x < X - 1 && a[j].w < 0 && yy(j / P) > -3.7f) {
                float w = a[j + P].x - a[j - P].x - a[j + 1].y + a[j - 1].y;
                swirl += w * w;
            }
        }
        atomicAdd(diag, mass - (7 / dx));
        atomicMax((int *)(diag + 1), __float_as_int(top + 10));
        atomicMax((int *)(diag + 2), __float_as_int(speed));
        atomicAdd(diag + 3, swirl);
        atomicMax((int *)(diag + 5), __float_as_int(res));
    }
}
template <class T> T *make(int count = L) {
    T *v;
    CHECK(cudaMalloc(&v, count * sizeof(T)));
    CHECK(cudaMemset(v, 0, count * sizeof(T)));
    return v;
}
int main(int argc, char **argv) {
    float tension = referenceTension;
#ifdef LOWER_MAGNET
    const bool orientedTest = argc == 2 && strcmp(argv[1], "--tilt-test") == 0;
    const bool pairTest = argc == 2 && strcmp(argv[1], "--pair-test") == 0;
    if (argc == 2 && (pairTest || orientedTest || strcmp(argv[1], "--field-test") == 0)) {
        FILE *in = fopen("points.bin", "rb"), *out = fopen("fields.bin", "wb");
        if (!in || !out)
            return 10;
        LowerAssembly magnet;
        V points[256];
        auto gpu = make<V>(256);
        while (true) {
            int ch = fgetc(in);
            if (ch == EOF)
                break;
            ungetc(ch, in);
            if (!magnet.load(in, orientedTest, pairTest) || fread(points, sizeof(points), 1, in) != 1)
                return 10;
            CHECK(cudaMemcpy(gpu, points, sizeof(points), cudaMemcpyHostToDevice));
            checkLower<<<1, 256>>>(magnet, gpu);
            CHECK(cudaMemcpy(points, gpu, sizeof(points), cudaMemcpyDeviceToHost));
            if (fwrite(points, sizeof(points), 1, out) != 1)
                return 10;
        }
        return fclose(out);
    }
    // Oriented streams append a unit magnetization vector to each sample.
    const bool oriented = argc == 11 && strcmp(argv[10], "--tilt") == 0;
    const bool pair = argc == 11 && strcmp(argv[10], "--pair") == 0;
    if (argc == 10 || oriented || pair) {
        char *end = nullptr;
        tension = strtof(argv[9], &end);
        if (!std::isfinite(tension) || tension <= 0 || *end)
            return 11;
        CHECK(cudaMemcpyToSymbol(sigma, &tension, sizeof(float)));
    }
    if (argc != 9 && argc != 10 && !oriented && !pair)
        return 10;
    FILE *lower = fopen("lower.bin", "rb");
    if (!lower)
        return 10;
#endif
    if (argc < 6)
        return 1;
    int steps = atoi(argv[1]), frames = atoi(argv[2]), save = atoi(argv[3]);
    float bias = atof(argv[4]), amp = atof(argv[5]), dt = 1.f / (steps * 90);
    FILE *path = fopen("path.bin", "rb");
    if (!path)
        return 3;
    bool flat = argc > 6 && atoi(argv[6]) == 1;
    if (flat && save)
        return 6;
    FILE *out = save ? fopen("fluid.bin", "wb") : nullptr;
    if (save && !out)
        return 3;
    auto a = make<Q>(), b = make<Q>(), c = make<Q>();
    auto ext = make<V>(), ind = make<V>(), n = make<V>();
    auto fill = make<float>(), work = make<float>(3 * L), diag = make<float>(8);
    auto packed = make<short>();
    auto freq = make<float2>(3 * S);
    int dims[] = {Y, Z, X};
    cufftHandle forward, inverse;
    CHECK(cufftPlanMany(&forward, 3, dims, nullptr, 1, L, nullptr, 1, S, CUFFT_R2C, 3));
    CHECK(cufftPlanMany(&inverse, 3, dims, nullptr, 1, S, nullptr, 1, L, CUFFT_C2R, 3));
    auto fft = [&](bool mag, float step) {
        CHECK(cufftExecR2C(forward, work, freq));
        project<<<(S + 255) / 256, 256>>>(freq, step, mag);
        CHECK(cufftExecC2R(inverse, freq, work));
    };
    // Optional broadband surface displacement in mm. No ongoing forcing.
    float *seed = nullptr;
    if (argc >= 9) {
        std::vector<float> start(P);
        FILE *input = fopen(argv[8], "rb");
        if (!input || fread(start.data(), sizeof(float), P, input) != P)
            return 9;
        fclose(input);
        seed = make<float>(P);
        CHECK(cudaMemcpy(seed, start.data(), P * sizeof(float), cudaMemcpyHostToDevice));
    }
    RUN(init, a, seed);
#ifdef CONSERVATIVE
    Transport transport{make<float>(), make<float2>(), make<unsigned char>(), dt / dx};
    RUN(initializeLiquid, a, transport.liquid);
    auto liquid = transport.liquid;
#else
    const float *liquid = nullptr;
#endif
    if (seed)
        CHECK(cudaFree(seed));
    std::vector<short> raw(L);
    float offset = 0;
    printf("grid %d steps %d dt %g fixed-slab test %d tension_mN_m %g\n", X, steps, dt, (int)flat,
           tension);
    for (int j = 0; j < frames; j++) {
        for (int m = 0; m < steps; m++) {
#ifdef FISHING
            Face pose;
            if (fread(&pose, sizeof(Face), 1, path) != 1)
                return 4;
            CHECK(cudaMemcpyToSymbol(tip, &pose, sizeof(Face)));
#endif
            Driver driver{};
            if (argc > 7) {
                driver.count = atoi(argv[7]);
                if (driver.count < 1 || driver.count > maxPoles ||
                    fread(&driver.bias, sizeof(float), 1, path) != 1 ||
                    fread(driver.poles, sizeof(float4), driver.count, path) != driver.count)
                    return 4;
            } else {
                float pos[3];
                if (fread(pos, sizeof(float), 3, path) != 3)
                    return 4;
                float power = fminf(1.f, fmaxf(0.f, (33 - pos[2]) / 12.f));
                driver.bias = bias * (.62f + .38f * power);
                driver.count = 1;
                float r = 15.5f / pos[2];
                driver.poles[0] = {pos[0], pos[1], pos[2], amp * power * r * r * r};
            }
#ifdef LOWER_MAGNET
            if (driver.bias != 0 || !driver.lower.load(lower, oriented, pair))
                return 10;
            // Pressure gauge for the upright reference disc only. The actual field uses the full
            // axis.
            float current = driver.lower.disc[0].axial();
#else
            float current = driver.bias;
#endif
            float h0 = current / (1 + chi);
            for (int ii = 0; ii < 5; ii++)
                h0 = current / (1 + ms * (1 / tanhf(tau * h0) - 1 / (tau * h0)) / h0);
            float base = mu * ms / tau * logf(sinhf(tau * h0) / (tau * h0)) +
                         .5f * mu * (current - h0) * (current - h0);
            RUN(setup, a, ext, fill, driver, offset / steps);
            RUN(geometry, a, n);
            int it = j + m == 0 ? 14 : (m == steps - 1 ? (argc >= 9 ? 5 : 3) : 1);
            for (int t = 0; t < it; t++) {
                RUN(polarize, ext, ind, fill, work, flat);
                fft(true, dt);
                RUN(relax, ind, work);
            }
            RUN(advect, a, b, dt);
            RUN(force, a, b, ext, ind, fill, n, work, dt, base, flat, liquid);
            fft(false, dt);
#ifdef CONSERVATIVE
            if (pose.y < heightMM - 7 + dx) {
                for (int wall = 0; wall < 3; ++wall) {
                    RUN(constrainWall, work);
                    fft(false, 0.f);
                }
            }
#endif
            RUN(correct, a, b, c, work, dt);
#ifdef CONSERVATIVE
            transport.advance(n, work, c, (j * steps + m) % 2);
#endif
            std::swap(a, c);
            if ((j * steps + m) % 3 == 0) {
                RUN(reinit, a, c);
                std::swap(a, c);
            }
        }
        CHECK(cudaMemset(diag, 0, 8 * sizeof(float)));
        RUN(polarize, ext, ind, fill, work, flat);
        fft(true, dt);
        RUN(stats, a, work, ind, diag, packed);
#ifdef CONSERVATIVE
        fractionStats<<<(P + 255) / 256, 256>>>(transport.liquid, diag);
#endif
        float v[8];
        CHECK(cudaMemcpy(v, diag, sizeof(v), cudaMemcpyDeviceToHost));
#ifndef CONSERVATIVE
        offset = -v[0] / P;
#endif
        float speed = sqrtf(v[2]);
        printf("%d %.6f %.6f %.5f %.4f %.6f", j, v[1] - 10, v[0] * dx / P, speed,
               sqrtf(v[3] / P) / (2 * dx), sqrtf(v[5]));
#ifdef CONSERVATIVE
        printf(" %.9f %.6f", v[6] * dx / P, v[7] * dx * dx * dx);
#endif
        puts("");
        fflush(stdout);
        if (v[4] || fabsf(offset) > .2f || speed * dt > dx * .91f || v[1] > heightMM + 1.9f)
            return 7;
        if (save && j % save == 0) {
            CHECK(cudaMemcpy(raw.data(), packed, L * sizeof(short), cudaMemcpyDeviceToHost));
            if (fwrite(raw.data(), sizeof(short), L, out) != L)
                return 8;
        }
    }
    return save ? fclose(out) : 0;
}
