// Flat-ended translating pole shoe. Distances are positive inside the metal.
struct Face {
    float x, y, z, vx, vy, vz;
};
__constant__ Face tip;
D float solid(int x, int y, int z) {
    float u = (x + .5f) * dx - .5f * SPAN_MM - tip.x, v = (z + .5f) * dx - .5f * SPAN_MM - tip.z;
    return fminf(5.9f - sqrtf(u * u + v * v), yy(y) - tip.y) / dx;
}
D V entrain(V u, int x, int y, int z) {
    float k = __saturatef(1 + solid(x, y, z) / 1.8f);
    V vel = {tip.vx, tip.vy, tip.vz};
    return u + (vel - u) * (k * k * (3 - 2 * k));
}
