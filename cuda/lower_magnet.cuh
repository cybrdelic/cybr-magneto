// Uniformly magnetized axially, surrounded by nonmagnetic material.
// The bound current on the rim is integrated analytically in height.
// Integrate the remaining half circle with symmetric midpoint quadrature.
// External H in kA/m. All lengths in mm, remanence in tesla.
struct LowerMagnet {
    float radius, thickness, remanence, depth;
    // The pivot is the disc center, at (0,-depth-thickness/2,0).
    V axis;
    bool load(FILE *src, bool oriented) {
        float params[4];
        if (fread(params, sizeof(float), 4, src) != 4)
            return false;
        radius = params[0];
        thickness = params[1];
        remanence = params[2];
        depth = params[3];
        axis = {0, 1, 0};
        if (oriented && fread(&axis, sizeof(V), 1, src) != 1)
            return false;
        float len = axis.x * axis.x + axis.y * axis.y + axis.z * axis.z;
        // Every cell must be above the plane of the upper pole face.
        float clearance = (depth + thickness * .5f - 7) * axis.y - .5f * thickness -
                          .5f * SPAN_MM * (fabsf(axis.x) + fabsf(axis.z));
        if (!(fabsf(len - 1) < 1.e-5f && axis.y > 0 && clearance > 0))
            return false;

        return std::isfinite(radius + thickness + remanence + depth) && radius > 0 && thickness > 0 &&
               remanence > 0 && depth > 7.f;
    }
    __host__ __device__ float axial() const {
        float a = radius, u = depth, v = u + thickness;
        return (remanence * 500.f / mu) * (v / sqrtf(a * a + v * v) - u / sqrtf(a * a + u * u));
    }
    D V field(float x, float y, float z) const {
        V p = {x, y + depth + .5f * thickness, z};
        float along = dot(p, axis);
        V radialDir = p - axis * along;
        float r = sqrtf(dot(radialDir, radialDir));
        float d = along - .5f * thickness, b = d + thickness, a = radius;
        float radial = 0, vertical = 0;
        constexpr int count = 24;
#pragma unroll
        for (int j = 0; j < count; ++j) {
            float c = cosf(pi * (j + .5f) / count);
            float q = r * r + a * a - 2 * a * r * c;
            float nearInv = rsqrtf(q + d * d), farInv = rsqrtf(q + b * b);
            // Rationalized forms stay well conditioned above the pole edge.
            float common = nearInv * farInv;
            radial += c * common * common / (nearInv + farInv);
            vertical += (a - r * c) * common * common / (b * farInv + d * nearInv);
        }
        float scale = 500.f * remanence / mu * a * thickness * (b + d) / count;
        float k = scale * radial / fmaxf(1.e-7f, r);
        return radialDir * k + axis * (vertical * scale);
    }
};

// The offset pair shares a carrier parallel to the bath. Each record
// contains radius, thickness, remanence, pole depth, center x, center z.
// Superpose the applied H vectors before solving the liquid magnetization.
struct LowerAssembly {
    LowerMagnet disc[2];
    float2 center[2];
    int count;

    bool load(FILE *src, bool oriented, bool pair) {
        count = pair ? 2 : 1;
        for (int i = 0; i < count; ++i) {
            if (!disc[i].load(src, oriented))
                return false;
            center[i] = {0, 0};
            if (pair && (fread(&center[i], sizeof(float2), 1, src) != 1 ||
                         !std::isfinite(center[i].x + center[i].y)))
                return false;
        }
        if (pair && hypotf(center[0].x - center[1].x, center[0].y - center[1].y) <
                        disc[0].radius + disc[1].radius)
            return false;
        return true;
    }
    D V field(float x, float y, float z) const {
        V h = {0, 0, 0};
        for (int i = 0; i < count; ++i)
            h = h + disc[i].field(x - center[i].x, y, z - center[i].y);
        return h;
    }
};

// Sample exactly the same device implementation as the volume kernel.
__global__ void checkLower(LowerAssembly magnet, float3 *probes) {
    int i = threadIdx.x;
    V p = probes[i];
    probes[i] = magnet.field(p.x, p.y, p.z);
}
