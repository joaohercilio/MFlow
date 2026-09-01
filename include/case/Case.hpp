#ifndef MFLOW_CASE_HPP
#define MFLOW_CASE_HPP

#include <cmath>
#include <fstream>
#include <istream>
#include <string>
#include <vector>

#include "case/Config.hpp"
#include "output/VtkWriter.hpp"
#include "core/Fields.hpp"
#include "core/Index.hpp"


/**
 * @brief A three-component dictionary value
 */
struct Vector
{
    double v[3] = {0.0, 0.0, 0.0};

    double &operator[](int d) { return v[d]; }
    double operator[](int d) const { return v[d]; }
};


/**
 * @brief Reads three numbers into a vector
 */
inline std::istream &operator>>(std::istream &in, Vector &vector)
{
    in >> vector[0] >> vector[1] >> vector[2];
    return in;
}


/**
 * @brief One named point of the domain to collect data
 */
struct Probe
{
    std::string name;
    int x = 0, y = 0, z = 0;
};

/**
 * @brief The six domain faces, ordered so that face/2 is the axis and face%2 the side
 */
enum class Face : int {
    xMin = 0, xMax, yMin, yMax, zMin, zMax, Count
};

constexpr int FACE_COUNT = static_cast<int>(Face::Count);


/**
 * @brief The dictionary name of a face
 */
inline const char *faceName(Face f)
{
    switch (f) {
    case Face::xMin: return "xMin";
    case Face::xMax: return "xMax";
    case Face::yMin: return "yMin";
    case Face::yMax: return "yMax";
    case Face::zMin: return "zMin";
    case Face::zMax: return "zMax";
    default: return "?";
    }
}


/** @returns The axis the face is normal to (0 = x, 1 = y, 2 = z) */
inline constexpr int faceAxis(Face f) { return static_cast<int>(f) / 2; }

/** @returns True for the face at the high end of its axis */
inline constexpr bool faceIsMax(Face f) { return static_cast<int>(f) % 2 == 1; }


/**
 * @brief What a dictionary asks of one face
 */
struct FaceSpec
{
    enum class Kind { Periodic, Wall, MovingWall, Velocity, Outflow };

    Kind kind = Kind::Periodic;
    Vector velocity;

    /** @returns True when the face prescribes a velocity */
    [[nodiscard]] bool isWall() const
    {
        return kind == Kind::Wall || kind == Kind::MovingWall || kind == Kind::Velocity;
    }

    /** @returns True when the face needs a boundary layer written for it */
    [[nodiscard]] bool isBoundary() const { return kind != Kind::Periodic; }
};


/**
 * @brief Parses a face specification out of a dictionary value
 */
inline std::istream &operator>>(std::istream &in, FaceSpec &spec)
{
    std::string kind;
    if (!(in >> kind)) return in;

    if (kind == "periodic") {
        spec.kind = FaceSpec::Kind::Periodic;
    } else if (kind == "wall") {
        spec.kind = FaceSpec::Kind::Wall;
    } else if (kind == "movingWall") {
        spec.kind = FaceSpec::Kind::MovingWall;
        in >> spec.velocity;
    } else if (kind == "velocity") {
        spec.kind = FaceSpec::Kind::Velocity;
        in >> spec.velocity;
    } else if (kind == "outflow") {
        spec.kind = FaceSpec::Kind::Outflow;
    } else {
        in.setstate(std::ios::failbit);
    }
    return in;
}


/**
 * @brief A yes/no dictionary value
 */
struct Switch
{
    bool value = false;
    operator bool() const { return value; }
};


inline std::istream &operator>>(std::istream &in, Switch &s)
{
    std::string word;
    if (!(in >> word)) return in;

    if (word == "yes" || word == "true" || word == "on" || word == "1")
        s.value = true;
    else if (word == "no" || word == "false" || word == "off" || word == "0")
        s.value = false;
    else
        in.setstate(std::ios::failbit);

    return in;
}


/**
 * @brief A parenthesised list of names, as in  fields (rho u nodeKind);
 */
struct NameList
{
    std::vector<std::string> names;
};


inline std::istream &operator>>(std::istream &in, NameList &list)
{
    std::string word;
    while (in >> word) {
        if (!word.empty() && word.front() == '(') word.erase(0, 1);
        if (!word.empty() && word.back() == ')') word.pop_back();
        if (!word.empty()) list.names.push_back(word);
    }
    in.clear();
    return in;
}


/**
 * @brief When one output runs
 *
 * saveFirst and saveLast decide the two ends of the run on their own.
 * writeInterval applies only to the steps between them, so the final state is
 * never lost to nSteps not being a multiple of it.
 */
struct Schedule
{
    int interval = 0;
    bool first = true;
    bool last = true;

    [[nodiscard]] bool wants(int step, int firstStep, int lastStep) const
    {
        if (interval <= 0) return false;
        if (step == firstStep) return first;
        if (step == lastStep) return last;
        return step % interval == 0;
    }
};


/**
 * @brief One selected diagnostic and how often it runs
 */
struct FunctionObject
{
    std::string name;
    Schedule schedule;
};


inline const char *const GLOBAL_QUANTITIES[] = {"conservation", "turbulence", "forces"};


/**
 * @brief Everything a dictionary describes about one run
 */
struct Case
{
    int steps = 0;
    int writeInterval = 0;
    Force force;

    dfloat u0[3] = {0.0, 0.0, 0.0};
    std::vector<float> field;

    std::vector<uint8_t> regionId;
    std::vector<dfloat> regionVelocity;
    std::vector<uint8_t> nodeKind;
    std::vector<std::string> regionNames;
    int8_t domainNormal[FACE_COUNT] = {0, 0, 0, 0, 0, 0};
    int nextRegion = 1;
    FaceSpec faces[FACE_COUNT];
    std::vector<FunctionObject> objects;
    Schedule saveVTI;
    std::vector<VtiField> vtiFields;

    bool saveFirst = true;
    bool saveLast = true;

    std::vector<Probe> probes;
    Schedule probeSchedule;
    Schedule checkpointSchedule;
    std::string checkpointFile = "checkpoint.bin";

    /**
     * @brief Builds the case from config dict
     */
    static Case fromConfig(const Config &config)
    {
        setDomain(config.get<int>("geometry.nx"),
                  config.get<int>("geometry.ny"),
                  config.get<int>("geometry.nz"));
        setRelaxation(config.get<dfloat>("collision.tau"));

        Case c;
        c.steps = config.get<int>("timeControl.nSteps");
        c.writeInterval = config.getOr<int>("timeControl.writeInterval", 0);
        c.saveFirst = config.getOr<Switch>("timeControl.saveFirst", Switch{true});
        c.saveLast = config.getOr<Switch>("timeControl.saveLast", Switch{true});

        const Vector force = config.getOr<Vector>("collision.force", Vector{});
        c.force.x_t30 = SCALE_U * static_cast<dfloat>(force[0]);
        c.force.y_t30 = SCALE_U * static_cast<dfloat>(force[1]);
        c.force.z_t30 = SCALE_U * static_cast<dfloat>(force[2]);

        const Vector u0 = config.getOr<Vector>("initialField.u", Vector{});
        for (int d = 0; d < 3; ++d) c.u0[d] = static_cast<dfloat>(u0[d]);

        c.regionId.assign(NODE_COUNT, REGION_FLUID);
        c.regionVelocity.assign(3 * 256, 0.0);
        c.nodeKind.assign(256, NODE_FLUID);
        c.regionNames.assign(256, std::string{});

        c.loadField(config);
        c.loadGeometry(config);
        c.applyFaces(config);
        c.loadGlobalQuantities(config);
        c.loadProbes(config);

        c.saveVTI = c.readSchedule(config, "saveVTI", c.writeInterval);
        c.loadVtiFields(config);
        c.checkpointSchedule = c.readSchedule(config, "checkpoint", 0);
        c.checkpointFile = config.getOr<std::string>("checkpoint.file",
                                                     std::string("checkpoint.bin"));

        return c;
    }

    /**
     * @brief Looks up a selected diagnostic
     */
    [[nodiscard]] Schedule schedule(const char *name) const
    {
        for (const auto &o : objects)
            if (o.name == name) return o.schedule;
        return {};
    }

private:
    /**
     * @brief Reads writeInterval, saveFirst and saveLast for one output block
     */
    [[nodiscard]] Schedule readSchedule(const Config &config, const std::string &prefix,
                                        int defaultInterval) const
    {
        Schedule s;
        s.interval = config.getOr<int>(prefix + ".writeInterval", defaultInterval);
        s.first = config.getOr<Switch>(prefix + ".saveFirst", Switch{saveFirst});
        s.last = config.getOr<Switch>(prefix + ".saveLast", Switch{saveLast});
        return s;
    }

    /**
    * @brief Reads the probes block
    */
    void loadProbes(const Config &config)
    {
        probeSchedule = readSchedule(config, "probes", 100);

        const int n[3] = {NX, NY, NZ};

        for (const auto &key : config.keys("probes")) {
            if (key == "writeInterval" || key == "saveFirst" || key == "saveLast") continue;

            const Vector point = config.get<Vector>("probes." + key);

            Probe probe;
            probe.name = key;
            probe.x = static_cast<int>(std::lround(point[0]));
            probe.y = static_cast<int>(std::lround(point[1]));
            probe.z = static_cast<int>(std::lround(point[2]));

            const int c[3] = {probe.x, probe.y, probe.z};
            for (int d = 0; d < 3; ++d)
                if (c[d] < 0 || c[d] >= n[d])
                    throw std::runtime_error(
                        "probes." + key + ": (" + std::to_string(probe.x) + ", " +
                        std::to_string(probe.y) + ", " + std::to_string(probe.z) +
                        ") is outside the domain " + std::to_string(NX) + "x" +
                        std::to_string(NY) + "x" + std::to_string(NZ));

            probes.push_back(probe);
        }

        if (probes.empty()) probeSchedule.interval = 0;
    }


    /**
     * @brief Reads the field selection of saveVTI
     */
    void loadVtiFields(const Config &config)
    {
        std::vector<std::string> names =
            config.getOr<NameList>("saveVTI.fields", NameList{}).names;

        if (names.empty()) names = {"rho", "u", "nodeKind"};

        for (const auto &name : names) {
            const VtiFieldInfo *found = nullptr;
            for (const VtiFieldInfo &info : VTI_FIELDS)
                if (name == info.name) found = &info;

            if (!found) {
                std::string list;
                for (const VtiFieldInfo &info : VTI_FIELDS)
                    list += std::string(list.empty() ? "" : ", ") + info.name;
                throw std::runtime_error("saveVTI.fields: unknown field '" + name +
                                         "', expected one of " + list);
            }

            if (found->id == VtiField::StrainRate && std::abs(TAU - dfloat(1)) < dfloat(1e-6))
                throw std::runtime_error(
                    "saveVTI.fields: strainRate needs tau different from 1. The stored moments "
                    "are post-collision, so at tau = 1 the collision has erased the "
                    "non-equilibrium part the strain rate is taken from.");

            vtiFields.push_back(found->id);
        }
    }

    /**
     * @brief Reads the globalQuantities block
     */
    void loadGlobalQuantities(const Config &config)
    {
        const auto &names = config.blocks("globalQuantities");

        if (names.empty()) {
            if (writeInterval > 0)
                objects.push_back({"conservation",
                                   readSchedule(config, "globalQuantities.conservation",
                                                writeInterval)});
            return;
        }

        for (const auto &name : names) {
            bool known = false;
            for (const char *candidate : GLOBAL_QUANTITIES)
                known = known || name == candidate;

            if (!known) {
                std::string list;
                for (const char *candidate : GLOBAL_QUANTITIES)
                    list += std::string(list.empty() ? "" : ", ") + candidate;
                throw std::runtime_error("globalQuantities: unknown quantity '" + name +
                                         "', expected one of " + list);
            }

            const Schedule schedule =
                readSchedule(config, "globalQuantities." + name, writeInterval);
            if (schedule.interval <= 0) continue;

            if (name == "turbulence" && std::abs(TAU - dfloat(1)) < dfloat(1e-6))
                throw std::runtime_error(
                    "globalQuantities.turbulence: needs tau different from 1. The stored moments "
                    "are post-collision, so at tau = 1 the collision has erased the "
                    "non-equilibrium part the strain rate is taken from.");

            objects.push_back({name, schedule});
        }
    }

    /**
     * @brief Rejects a binary input whose size does not match the domain
     */
    static void requireSize(const std::filesystem::path &path, size_t expected,
                            const char *key, const char *what)
    {
        const auto actual = std::filesystem::file_size(path);
        if (actual != expected)
            throw std::runtime_error(std::string(key) + ": '" + path.string() + "' has " +
                                     std::to_string(actual) + " bytes, expected " +
                                     std::to_string(expected) + " (" + what + ")");
    }

    /**
     * @brief Reads the initial density and velocity field, if the case names one
     */
    void loadField(const Config &config)
    {
        const std::string name = config.getOr<std::string>("initialField.file", std::string{});
        if (name.empty()) return;

        const auto path = config.caseRoot() / name;
        std::ifstream file(path, std::ios::binary);
        if (!file)
            throw std::runtime_error("initialField.file: cannot open '" + path.string() + "'");

        const size_t bytes = std::filesystem::file_size(path);
        if (bytes != 4 * NODE_COUNT * sizeof(float) && bytes != 10 * NODE_COUNT * sizeof(float))
            requireSize(path, 4 * NODE_COUNT * sizeof(float), "initialField.file",
                        "4*nx*ny*nz float32 values, or 10*nx*ny*nz with the strain rate");

        field.resize(bytes / sizeof(float));

        file.read(reinterpret_cast<char *>(field.data()),
                  static_cast<std::streamsize>(bytes));
    }

    /**
     * @brief Reads the voxel geometry and names its regions, if the case names one
     */
    void loadGeometry(const Config &config)
    {
        const std::string name = config.getOr<std::string>("geometry.file", std::string{});
        if (name.empty()) return;

        const auto path = config.caseRoot() / name;
        std::ifstream file(path, std::ios::binary);
        if (!file)
            throw std::runtime_error("geometry.file: cannot open '" + path.string() + "'");

        requireSize(path, NODE_COUNT, "geometry.file", "nx*ny*nz bytes");

        std::vector<uint8_t> voxels(NODE_COUNT);
        file.read(reinterpret_cast<char *>(voxels.data()),
                  static_cast<std::streamsize>(NODE_COUNT));

        for (int z = 0; z < NZ; ++z)
            for (int y = 0; y < NY; ++y)
                for (int x = 0; x < NX; ++x) {
                    const uint8_t v = voxels[(static_cast<size_t>(z) * NY + y) * NX + x];
                    if (v == 0) continue;

                    regionId[idxScalarGlobal(x, y, z)] = v;
                    nodeKind[v] = NODE_SOLID;
                    if (regionNames[v].empty())
                        regionNames[v] = config.getOr<std::string>(
                            "geometry.region." + std::to_string(v), "solid");
                }
    }


    /**
     * @brief Turns the face specifications into solid layers
     */
    void applyFaces(const Config &config)
    {
        static const char *const AXIS = "xyz";

        for (int i = 0; i < FACE_COUNT; ++i) {
            const Face face = static_cast<Face>(i);
            faces[i] = config.getOr<FaceSpec>(
                std::string("boundaries.") + faceName(face), FaceSpec{});

            const int axis = faceAxis(face);
            if (faces[i].kind != FaceSpec::Kind::MovingWall) continue;
            if (faces[i].velocity[axis] == 0.0) continue;

            throw std::runtime_error(
                std::string("boundaries.") + faceName(face) +
                ": a movingWall cannot have a velocity along its own normal (" +
                AXIS[axis] + "). Its density closure is a mass balance that assumes "
                "nothing crosses the plane. Use 'velocity' for a plane the fluid crosses.");
        }

        applyFacesDirichlet();
    }

    /**
    * @brief Writes the wet-node layer of the regularized boundary condition
    */
    void applyFacesDirichlet()
    {
        const int n[3] = {NX, NY, NZ};

        int faceId[FACE_COUNT];

        for (int i = 0; i < FACE_COUNT; ++i) {
            faceId[i] = -1;
            if (!faces[i].isBoundary()) continue;

            if (nextRegion > 255)
                throw std::runtime_error("boundaries: out of region ids");

            const Face face = static_cast<Face>(i);
            const FaceSpec::Kind kind = faces[i].kind;

            faceId[i] = nextRegion++;
            regionNames[faceId[i]] = faceName(face);
            domainNormal[i] = faceIsMax(face) ? 1 : -1;

            nodeKind[faceId[i]] =
                kind == FaceSpec::Kind::Outflow  ? NODE_OUTFLOW
              : kind == FaceSpec::Kind::Velocity ? NODE_INFLOW
                                                 : NODE_DIRICHLET;

            for (int d = 0; d < 3; ++d)
                regionVelocity[3 * faceId[i] + d] =
                    SCALE_U * static_cast<dfloat>(faces[i].velocity[d]);
        }

        for (int z = 0; z < NZ; ++z)
            for (int y = 0; y < NY; ++y)
                for (int x = 0; x < NX; ++x) {
                    const int c[3] = {x, y, z};

                    int owner = -1;

                    for (int i = 0; i < FACE_COUNT; ++i) {
                        if (faceId[i] < 0) continue;

                        const Face face = static_cast<Face>(i);
                        const int axis = faceAxis(face);
                        if (c[axis] != (faceIsMax(face) ? n[axis] - 1 : 0)) continue;

                        const bool wins = owner < 0 ||
                            (faces[owner].kind == FaceSpec::Kind::Outflow &&
                             faces[i].kind != FaceSpec::Kind::Outflow);
                        if (wins) owner = i;
                    }

                    const size_t node = idxScalarGlobal(x, y, z);

                    if (owner >= 0 && nodeKind[regionId[node]] != NODE_SOLID)
                        regionId[node] = static_cast<uint8_t>(faceId[owner]);
                }
    }

};


#endif //MFLOW_CASE_HPP
