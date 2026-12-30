// Contact-shot mesh transport. The BLAS keeps a fixed index buffer while
// marching-cubes triangle connectivity changes at the neck.
namespace pickup {
constexpr u32 capacity = 180000;
struct Point {
    glm::vec3 p, n;
};
static_assert(sizeof(Point) == 24);
MeshData liquid() {
    MeshData m;
    m.name = "Capillary surface";
    m.dynamic = true;
    m.vertices.resize(3 * capacity);
    m.indices.resize(3 * capacity);
    for (u32 i = 0; i < 3 * capacity; i++)
        m.indices[i] = i;
    return m;
}
// Cross-section of the machined pickup: lapped face, rolled edge, score
// lines, diamond grip, undercut, shoulder and the upper stem.
MeshData shoe() {
    MeshData m;
    m.name = "Nickel pole shoe";
    m.dynamic = true;
    constexpr int W = 480;
    std::vector<glm::vec2> rings;
    auto row = [&](float r, float y) { rings.emplace_back(r, y); };
    row(.001f, 0);
    row(3.9f, 0);
    row(5.68f, 0);
    for (int j = 0; j <= 12; j++) {
        float t = j * .13089969f;
        row(5.78f + .22f * sinf(t), .22f - .22f * cosf(t));
    }
    row(6, .36f);
    for (float y : {.59f, .81f, 3.82f, 4.04f}) {
        row(6, y - .063f);
        row(5.991f, y - .043f);
        row(5.935f, y - .016f);
        row(5.935f, y + .016f);
        row(5.991f, y + .043f);
        row(6, y + .063f);
        if (y == .81f) {
            row(6, 1.04f);
            row(5.97f, 1.1f);
            for (int j = 0; j <= 82; j++)
                row(5.965f, 1.12f + j * .029f);
            row(5.97f, 3.53f);
            row(6, 3.6f);
        }
    }
    row(6, 4.23f);
    row(5.985f, 4.28f);
    row(5.78f, 4.48f);
    row(5.71f, 4.5f);
    row(4.14f, 4.5f);
    row(4.03f, 4.53f);
    row(3.96f, 4.61f);
    row(3.94f, 4.75f);
    row(3.94f, 5.1f);
    row(4.14f, 5.29f);
    row(4.15f, 5.34f);
    row(4.15f, 25);
    for (auto ring : rings) {
        float r0 = ring.x, y = ring.y;
        for (int i = 0; i < W; i++) {
            float a = 6.2831853f * i / W, r = r0;
            if (y > 1.11f && y < 3.51f) {
                float u = cosf(60 * a + 10 * y), v = cosf(60 * a - 10 * y);
                r += .050f * std::min(u, v);
            }
            VertexGPU q{};
            q.position = unitScale * glm::vec3(r * cosf(a), y, r * sinf(a));
            m.vertices.push_back(q);
        }
    }
    u32 n = m.vertices.size();
    for (u32 i = 0; i < n; i++) {
        u32 right = i % W == W - 1 ? i - W + 1 : i + 1, left = i % W == 0 ? i + W - 1 : i - 1;
        auto p = [&](u32 j) { return m.vertices[j].position; };
        auto tangent = glm::normalize(p(right) - p(left));
        auto axis = p(i + W < n ? i + W : i) - p(i < W ? i : i - W);
        m.vertices[i].normal = glm::normalize(glm::cross(axis, tangent));
        m.vertices[i].tangent = glm::vec4(tangent, 1);
        if (i + W < n)
            m.indices.insert(m.indices.end(), {i, i + W, right, right, i + W, right + W});
    }
    return m;
}
// An optional machined viewing plate. Shares the liquid stream's mm-scale
// point format but is static and has independent connectivity and material.
MeshData aperture() {
    std::ifstream file("aperture.bin", std::ios::binary);
    u32 nv = 0, nt = 0;
    file.read(reinterpret_cast<char *>(&nv), 4);
    file.read(reinterpret_cast<char *>(&nt), 4);
    if (!file || !nv || !nt || nv > 500000 || nt > 1000000)
        throw std::runtime_error("Invalid aperture mesh");
    std::vector<Point> points(nv);
    MeshData m;
    m.name = "Optical bench aperture";
    m.vertices.reserve(nv);
    m.indices.resize(nt * 3);
    file.read(reinterpret_cast<char *>(points.data()), nv * sizeof(Point));
    file.read(reinterpret_cast<char *>(m.indices.data()), nt * 12);
    if (!file)
        throw std::runtime_error("Truncated aperture mesh");
    for (auto i : m.indices)
        if (i >= nv)
            throw std::runtime_error("Invalid aperture index");
    for (const auto &p : points) {
        VertexGPU v{};
        v.position = unitScale * p.p;
        v.normal = p.n;
        v.tangent = glm::vec4(glm::normalize(glm::vec3(-p.p.z, 0, p.p.x)), 1.f);
        m.vertices.push_back(v);
    }
    return m;
}
struct Stream {
    std::ifstream file;
    std::vector<Point> vertices;
    std::vector<glm::vec3> rest;
    u32 last = capacity;
    Stream(const std::string &name, const MeshData &metal) : file(name + ".mesh", std::ios::binary) {
        static const auto original = metal.vertices;
        for (auto &v : original)
            rest.push_back(v.position);
    }
    void read(MeshData &liquid, MeshData &metal, bool first) {
        glm::vec3 pose;
        u32 nv, nt;
        auto get = [&](auto *ptr, size_t bytes) {
            if (!file.read(reinterpret_cast<char *>(ptr), bytes))
                throw std::runtime_error("truncated pickup mesh");
        };
        get(&pose, 12);
        get(&nv, 4);
        get(&nt, 4);
        if (nt > capacity || !nt || nv > 3 * capacity)
            throw std::runtime_error("pickup surface budget");
        vertices.resize(nv);
        get(vertices.data(), nv * sizeof(Point));
        std::vector<u32> ix(3 * nt);
        get(ix.data(), ix.size() * 4);
        for (u32 i = 0; i < 3 * nt; i++) {
            auto &q = liquid.vertices[i];
            auto &v = vertices.at(ix[i]);
            q.position = unitScale * v.p;
            q.normal = v.n;
            q.tangent =
                glm::vec4(glm::normalize(glm::cross(v.n, fabsf(v.n.x) < .8f ? glm::vec3(1, 0, 0)
                                                                            : glm::vec3(0, 0, 1))),
                          1);
        }
        for (u32 i = 3 * nt; i < 3 * last; i++)
            liquid.vertices[i] = liquid.vertices[0];
        last = nt;
        for (u32 i = 0; i < rest.size(); i++)
            metal.vertices[i].position = rest[i] + unitScale * pose;
        liquid.gpuDirty = metal.gpuDirty = true;
        liquid.resetPrevVb = true;
        metal.resetPrevVb = first;
    }
};
} // namespace pickup
