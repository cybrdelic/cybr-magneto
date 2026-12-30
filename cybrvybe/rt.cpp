// CybrVybe live mesh stream. The offline solver supplies geometry only.
#include "gameplay/camera.hpp"
#include "renderer/renderer.hpp"
#include "scene/material.hpp"
#include "scene/mesh.hpp"
#include "scene/scene.hpp"
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <vector>

using namespace aether;
constexpr float unitScale = .040f; // world units / mm, uniform similarity for RT precision
#ifndef FERRO_SIDE
#define FERRO_SIDE 96
#endif
constexpr int side = FERRO_SIDE;
constexpr float halfSpan = side / 6.f;
constexpr float rimScale = halfSpan / 16.f;

#ifdef FISHING
#include "pickup.hpp"
#endif
struct Surface {
    explicit Surface(const std::string &name) : file(name, std::ios::binary) {}
    std::ifstream file;
    std::vector<float> h = std::vector<float>(side * side);
    static float cubic(float a, float b, float c, float d, float u) {
        return b + u * .5f * (c - a + u * (2 * a - 5 * b + 4 * c - d + u * (3 * (b - c) + d - a)));
    }
    float at(float x, float z) const {
        float m = std::max(std::abs(x), std::abs(z));
        if (m >= halfSpan - .7f)
            return 0;
        float u = x * 3 + (side - 1) * .5f, v = z * 3 + (side - 1) * .5f;
        auto p = h.data() + int(u) + side * int(v);
        float a[4];
        for (int j = 0; j < 4; ++j) {
            auto t = p + (j - 1) * side;
            a[j] = cubic(t[-1], t[0], t[1], t[2], u - int(u));
        }
        float f = glm::smoothstep(halfSpan - 5.4f, halfSpan - .7f, m);
        return cubic(a[0], a[1], a[2], a[3], v - int(v)) * (1 - f);
    }
    void get(int sample) {
        constexpr auto bytes = side * side * sizeof(float);
        file.seekg((long long)sample * bytes);
        if (!file.read((char *)h.data(), bytes))
            throw std::runtime_error("surface stream");
    }
};

// Central sheet with a graded border continuing into a turned meniscus.
// Outside rings transition from the rectangular sample lattice to the circular well.
constexpr int R = side == 96 ? 110 : 300, W = 2 * R + 1;
void deform(MeshData &mesh, const Surface &s) {
    auto &v = mesh.vertices;
    for (int z = 0; z < W; z++)
        for (int x = 0; x < W; x++) {
            auto &q = v[z * W + x];
            q.position.y = unitScale * s.at(q.position.x / unitScale, q.position.z / unitScale);
        }
    for (int z = 1; z < W - 1; z++)
        for (int x = 1; x < W - 1; x++) {
            int j = z * W + x;
            glm::vec3 dx = v[j + 1].position - v[j - 1].position;
            glm::vec3 dz = v[j + W].position - v[j - W].position;
            v[j].normal = glm::normalize(glm::cross(dz, dx));
            v[j].tangent = glm::vec4(glm::normalize(dx), -1.f);
        }
    mesh.gpuDirty = true;
}
MeshData bath(const Surface &s) {
    MeshData mesh;
    mesh.name = "APG liquid and meniscus";
    mesh.dynamic = true;
    auto &v = mesh.vertices;
    auto vertex = [&](glm::vec3 pos, glm::vec3 n) {
        VertexGPU q{};
        q.position = pos * unitScale;
        q.normal = n;
        q.u = pos.x / 86.f + .5f;
        q.v = pos.z / 86.f + .5f;
        v.push_back(q);
    };
    for (int z = -R; z <= R; z++)
        for (int x = -R; x <= R; x++)
            vertex({x * ((halfSpan - .4f) / R), 0, z * ((halfSpan - .4f) / R)}, {0, 1, 0});
    auto quad = [&](u32 a, u32 b, u32 c, u32 d) {
        mesh.indices.insert(mesh.indices.end(), {a, b, c, c, b, d});
    };
    for (int z = 0; z < W - 1; z++)
        for (int x = 0; x < W - 1; x++) {
            u32 i = z * W + x;
            quad(i, i + W, i + 1, i + W + 1);
        }
    std::vector<u32> edge;
    for (int x = 0; x < W - 1; x++)
        edge.push_back(x);
    for (int z = 0; z < W - 1; z++)
        edge.push_back(z * W + W - 1);
    for (int x = W - 1; x > 0; x--)
        edge.push_back((W - 1) * W + x);
    for (int z = W - 1; z > 0; z--)
        edge.push_back(z * W);
    auto prev = edge;
    for (int ring = 0; ring <= 42; ring++) {
        float r = ring == 0 ? 24.f : ring == 1 ? 34.f : 37.f + (ring - 2) * .125f;
        float h = .47f * expf(1.26f * (r - 41.5f));
        std::vector<u32> next;
        for (u32 j : edge) {
            auto d = glm::normalize(v[j].position);
            next.push_back((u32)v.size());
            vertex(d * (r * rimScale) + glm::vec3(0, h, 0),
                   glm::normalize(glm::vec3(0, 1, 0) - d * (h * 1.26f)));
        }
        for (int i = 0; i < (int)edge.size(); i++) {
            int k = (i + 1) % edge.size();
            quad(prev[i], prev[k], next[i], next[k]);
        }
        prev = std::move(next);
    }
    deform(mesh, s);
    mesh.resetPrevVb = true;
    return mesh;
}
// Lens cues are specified in millimetres, radians and exposure stops.
struct Lens {
    float az = -.273f, el = .206f, x = .28f, y = 2.42f, z = 0.f, distance = 63.f, focal = 94.f,
          aperture = 2.f, exposure = 0.f, rotation = 0.f;
    bool load(std::istream &in) {
        return bool(in >> az >> el >> x >> y >> z >> distance >> focal >> aperture >> exposure >>
                    rotation);
    }
    void apply(PhysicalCamera &c, Scene &scene) const {
        auto d = glm::vec3(sinf(az) * cosf(el), sinf(el), cosf(az) * cosf(el));
        c.position = (glm::vec3(x, y, z) + distance * d) * unitScale;
        c.yawDeg = glm::degrees(atan2f(-d.z, -d.x));
        c.pitchDeg = -glm::degrees(el);
        c.focalLengthMm = focal;
        c.sensorHeightMm = 18;
        c.focusDistance = distance * unitScale;
        c.fStop = aperture;
        c.autoExposure = false;
        c.shutterSpeedInv = 100;
        c.iso = 100;
        c.exposureCompensation = c.computeManualEV100() + exposure;
        scene.environment().envMapRotationDeg = rotation;
    }
};
struct Take {
    std::string base;
    int start, count, stride;
    Lens lens;
    bool stream;
};

static bool capture(Renderer &r, Scene &scene, u32 id, const RendererSettings &settings,
                    const Take &take, const std::string &output, int width) {
    // A take can carry a purpose-lit dome without changing other films.
    const auto dome = std::filesystem::absolute(take.base + ".hdr");
    scene.environment().envMapPath =
        (std::filesystem::exists(dome) ? dome : std::filesystem::absolute("window.hdr")).string();
#ifdef FISHING
    pickup::Stream stream(take.base, scene.meshes()[id + 1]);
#else
    Surface s(take.stream ? take.base + ".bin" : "rt-height.bin");
#endif
    std::ifstream cues;
    if (take.stream)
        cues.open(take.base + ".lens");
    Lens lens = take.lens;
    PhysicalCamera c;
    lens.apply(c, scene);
    c.updateBasis(width, width / 2);
    std::ofstream perf(take.base + ".csv");
    int active = 0;
    r.resetAccumulation();
    r.requestDlssReset();
    auto sync = [&](u32 idx, Scene &, PhysicalCamera &, Renderer &, bool &) {
        if (take.stream && !lens.load(cues))
            throw std::runtime_error("Invalid lens stream");
        lens.apply(c, scene);
        auto &m = scene.meshes()[id];
#ifdef FISHING
        stream.read(m, scene.meshes()[id + 1], idx == 0);
#else
        m.resetPrevVb = idx == 0;
        s.get(take.start + idx * take.stride);
        deform(m, s);
#endif
        return true;
    };
    auto done = [&](u32 idx) {
        bool rr = r.isDlssActive() && r.activeUpscaler() == UpscalerMode::DLSS_RR;
        active += int(rr);
        perf << idx << "," << rr << "," << r.lastFrameGpuMs() << std::endl;
        if (!rr)
            throw std::runtime_error("Ray reconstruction inactive");
    };
    bool ok = r.runHeadlessSession(scene, c, settings, sync, done, output, "", take.count,
                                   take.stream ? 1.f / 30 : float(take.stride) / 90, 14);
    return ok && active == take.count && perf.good();
}
int main(int argc, char **argv) {
    bool plate = false;
#ifdef FISHING
    plate = argc == 4 && std::string(argv[1]) == "--aperture";
#endif
    const bool batch = plate || (argc == 4 && std::string(argv[1]) == "--batch");
    if (!batch && argc != 10)
        return 2;
    int width = atoi(argv[batch ? 2 : 1]), height = width / 2;
    float scale = atof(argv[batch ? 3 : 4]), rough = batch ? .035f : atof(argv[6]);
    Scene scene;
    scene.clear();
    Surface s("");
    auto oil = materials::makeMatte("Black ester", glm::vec3(.0027f, .00194f, .00163f), rough);
    oil.gpu.ior = 1.47f;
    auto mat = scene.addMaterial(oil);
#ifdef FISHING
    auto id = scene.addMesh(pickup::liquid());
    auto tipID = scene.addMesh(pickup::shoe());
    auto nickel =
        scene.addMaterial(materials::makeMetal("Brushed nickel", glm::vec3(.64f, .59f, .51f), .225f));
#else
    auto id = scene.addMesh(bath(s));
#endif
    auto &reg = scene.registry();
    auto ent = reg.create();
    Transform tf{};
    reg.emplace<Transform>(ent, tf);
    reg.emplace<PrevTransform>(ent, PrevTransform{tf.matrix()});
    reg.emplace<MeshRenderer>(ent, MeshRenderer{id, mat, true, true});
#ifdef FISHING
    auto shoe = reg.create();
    reg.emplace<Transform>(shoe, tf);
    reg.emplace<PrevTransform>(shoe, PrevTransform{tf.matrix()});
    reg.emplace<MeshRenderer>(shoe, MeshRenderer{tipID, nickel, true, true});
    if (plate) {
        auto aperture = scene.addMesh(pickup::aperture());
        auto finish = scene.addMaterial(
            materials::makeMetal("Graphite titanium", glm::vec3(.082f, .087f, .096f), .34f));
        auto cover = reg.create();
        reg.emplace<Transform>(cover, tf);
        reg.emplace<PrevTransform>(cover, PrevTransform{tf.matrix()});
        reg.emplace<MeshRenderer>(cover, MeshRenderer{aperture, finish, true, true});
    }
#endif
    auto &env = scene.environment();
    env.envMapPath = std::filesystem::absolute("window.hdr").string();
    env.envMapPreserveRadiance = true;
    env.envMapIntensity = 1;
    env.sunIntensity = 0;
    env.fogDensity = 0;
    env.skyExposure = 1;
    scene.rebuildEmissiveLights();
    Renderer r;
    if (!r.init(nullptr, width, height, true, true))
        return 3;
    if (!r.isDlssRRAvailable()) {
        fprintf(stderr, "RR unavailable\n");
        r.shutdown();
        return 4;
    }
    RendererSettings set;
    set.applyRealtimePreset();
    set.upscalerMode = UpscalerMode::DLSS_RR;
    set.renderScale = scale;
    set.dynamicResEnabled = false;
    set.progressiveAccum = false;
    set.offlineReference = false;
    set.dlssFrameGenEnabled = false;
    set.restirDIEnabled = true;
    set.restirGIEnabled = false;
    set.radianceCacheEnabled = false;
    set.dofEnabled = batch || atof(argv[7]) > 0;
    set.bloomEnabled = false;
    set.motionBlurEnabled = false;
    set.hdrOutputEnabled = false;
    set.volumetricEnabled = false;
    set.fireParticlesEnabled = false;
    bool ok = true;
    if (batch) {
        std::string name;
        int count;
        while (std::cin >> name >> count) {
            if (name.find_first_not_of("abcdefghijklmnopqrstuvwxyz-") != std::string::npos ||
                count <= 0)
                return 6;
            Take t{name, 0, count, 1, {}, true};
            if (!capture(r, scene, id, set, t, name + ".rgba", width)) {
                ok = false;
                break;
            }
            std::cout << "TAKE_DONE " << name << std::endl;
        }
    } else {
        Take t{"rr", atoi(argv[2]), atoi(argv[3]), atoi(argv[8]), {}, false};
        t.lens.exposure = atof(argv[5]);
        t.lens.aperture = atof(argv[7]);
        ok = capture(r, scene, id, set, t, argv[9], width);
    }
    r.shutdown();
    return ok ? 0 : 8;
}
