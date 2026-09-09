#ifndef MFLOW_REPORT_HPP
#define MFLOW_REPORT_HPP

#include "case/Case.hpp"
#include "case/Geometry.hpp"
#include "core/HIP.hpp"
#include "functions/Conservation.hpp"

#include <cstdio>
#include <iomanip>
#include <iostream>
#include <string>
#include <utility>
#include <vector>

class Report
{
public:
    explicit Report(const Case &setup) : setup_(setup) {}

    void banner() const
    {
        std::cout << "\n  MR-LBM\n\n";

        const DeviceInfo device = deviceInfo();

        std::string spec;
        if (!device.arch.empty()) spec = device.arch + ", ";
        spec += grouped(device.memoryMB) + " MB";
        row("Device") << device.name << "   (" << spec << ")\n\n";

        row("Domain") << NX << " x " << NY << " x " << NZ
                      << "   (" << grouped(NODE_COUNT) << " cells)\n";
        row("Blocks") << NUM_BLOCK_X << " x " << NUM_BLOCK_Y << " x " << NUM_BLOCK_Z
                      << "   (" << BLOCK_SIZE_X << " x " << BLOCK_SIZE_Y << " x "
                      << BLOCK_SIZE_Z << " cells each)\n";
        row("Lattice") << "D3Q19\n";
        row("Precision") << (sizeof(dfloat) == 8 ? "double" : "float") << "\n\n";

        std::cout << std::defaultfloat << std::setprecision(6);
        row("Relaxation") << TAU << "   (nu = " << cs2 * (TAU - 0.5) << ")\n";

        if (!setup_.forceField.empty())
            row("Body force") << "per node\n";
        else if (setup_.force.x_t30 != 0 || setup_.force.y_t30 != 0 || setup_.force.z_t30 != 0)
            row("Body force") << setup_.force.x_t30 / SCALE_U << "  "
                              << setup_.force.y_t30 / SCALE_U << "  "
                              << setup_.force.z_t30 / SCALE_U << "\n";

        row("Steps") << setup_.steps << "\n\n";

        std::vector<std::pair<std::string, Schedule>> outputs;
        if (setup_.saveVTI.interval > 0) outputs.emplace_back("saveVTI", setup_.saveVTI);
        for (const auto &object : setup_.objects)
            outputs.emplace_back(object.name, object.schedule);
        if (setup_.probeSchedule.interval > 0)
            outputs.emplace_back("probes", setup_.probeSchedule);
        if (setup_.checkpointSchedule.interval > 0)
            outputs.emplace_back("checkpoint", setup_.checkpointSchedule);

        for (size_t i = 0; i < outputs.size(); ++i) {
            const Schedule &every = outputs[i].second;

            std::string ends;
            if (every.first) ends = "first";
            if (every.last) ends += std::string(ends.empty() ? "" : ", ") + "last";
            if (ends.empty()) ends = "-";

            row(i == 0 ? "Outputs" : "")
                << std::left << std::setw(NAME_W) << outputs[i].first
                << std::right << std::setw(12) << every.interval << " steps   "
                << std::left << ends << std::right << "\n";
        }
        if (!outputs.empty()) std::cout << "\n";

        for (int f = 0; f < FACE_COUNT; ++f) {
            row(f == 0 ? "Faces" : "")
                << std::left << std::setw(8) << faceName(static_cast<Face>(f));

            const FaceSpec &spec = setup_.faces[f];
            switch (spec.kind) {
                case FaceSpec::Kind::Periodic: std::cout << "periodic"; break;
                case FaceSpec::Kind::Wall:     std::cout << "wall"; break;
                case FaceSpec::Kind::MovingWall:
                    std::cout << "moving wall  (" << spec.velocity[0] << ", "
                              << spec.velocity[1] << ", " << spec.velocity[2] << ")";
                    break;
                case FaceSpec::Kind::Velocity:
                    std::cout << "velocity     (" << spec.velocity[0] << ", "
                              << spec.velocity[1] << ", " << spec.velocity[2] << ")";
                    break;
                case FaceSpec::Kind::Outflow:
                    std::cout << "outflow";
                    break;
            }
            std::cout << "\n" << std::right;
        }
        std::cout << "\n";

        // A single region only restates the domain cell count printed above.
        std::vector<size_t> cells(256, 0);
        size_t faceCells[FACE_COUNT] = {};

        for (int z = 0; z < NZ; ++z)
            for (int y = 0; y < NY; ++y)
                for (int x = 0; x < NX; ++x) {
                    const uint8_t r = setup_.regionId[idxScalarGlobal(x, y, z)];
                    const int face = r != REGION_FLUID
                                         ? -1 : faceAt(x, y, z, setup_.faceKind);
                    if (face < 0) ++cells[r];
                    else ++faceCells[face];
                }

        size_t distinct = 0;
        for (const size_t n : cells) if (n > 0) ++distinct;
        for (const size_t n : faceCells) if (n > 0) ++distinct;

        if (distinct > 1) {
            bool first = true;
            for (size_t r = 0; r < cells.size(); ++r) {
                if (cells[r] == 0) continue;
                row(first ? "Regions" : "")
                    << std::left << std::setw(NAME_W)
                    << (r == REGION_FLUID ? "fluid" : setup_.regionNames[r])
                    << std::right << std::setw(12) << grouped(cells[r]) << " cells\n";
                first = false;
            }
            for (int i = 0; i < FACE_COUNT; ++i) {
                if (faceCells[i] == 0) continue;
                row(first ? "Regions" : "")
                    << std::left << std::setw(NAME_W) << faceName(static_cast<Face>(i))
                    << std::right << std::setw(12) << grouped(faceCells[i]) << " cells\n";
                first = false;
            }
            std::cout << "\n";
        }

        const double mb = 1.0 / (1024 * 1024);
        const double memory[3] = {
            MOM_COUNT * sizeof(dfloat) * mb,
            4 * (GHOST_X_COUNT + GHOST_Y_COUNT + GHOST_Z_COUNT) * sizeof(dfloat) * mb,
            (NODE_COUNT * 2 + NUM_BLOCKS) * mb
        };
        const char *label[3] = {"moments", "interfaces", "geometry"};
        const double total = memory[0] + memory[1] + memory[2];

        for (int i = 0; i < 3; ++i)
            row(i == 0 ? "Memory" : "")
                << std::left << std::setw(NAME_W) << label[i] << std::right << std::setw(9)
                << std::fixed << std::setprecision(1) << memory[i] << " MB\n";

        row("") << std::setfill('-') << std::setw(MEM_RULE_W) << "" << std::setfill(' ') << "\n";
        row("") << std::left << std::setw(NAME_W) << "total" << std::right << std::setw(9)
                << total << " MB\n\n";

        std::cout << "  " << std::left << std::setw(STEP_W) << "step" << std::right
                  << std::setw(COL_W) << "elapsed"
                  << std::setw(COL_W) << "eta" << "\n"
                  << std::setfill('-') << std::setw(RULE_W) << "" << std::setfill(' ') << "\n"
                  << std::defaultfloat;
    }

    /**
     * @brief Reports how far the run has got
     *
     * Driven by the step count rather than by a diagnostic, so the run reports
     * progress whatever the case selects under globalQuantities.
     *
     * @param stepIndex step just completed
     * @param elapsedSeconds wall time since the run started
     * @param etaSeconds estimated time remaining, negative while still unknown
     */
    void progress(int stepIndex, double elapsedSeconds, double etaSeconds) const
    {
        const long long percent = setup_.steps > 0 ? 100LL * stepIndex / setup_.steps : 0;

        const std::string label =
            std::to_string(stepIndex) + " (" + std::to_string(percent) + "%)";

        std::cout << "  " << std::left << std::setw(STEP_W) << label << std::right
                  << std::setw(COL_W) << clock(elapsedSeconds)
                  << std::setw(COL_W) << (etaSeconds >= 0.0 ? clock(etaSeconds) : "-")
                  << "\n" << std::flush;
    }

    void summary(int stepsRun, double totalSeconds, double stepSeconds,
                 double outputSeconds) const
    {
        const double updates = static_cast<double>(stepsRun) * NODE_COUNT;
        const double other = totalSeconds - stepSeconds - outputSeconds;
        const auto share = [&](double part) {
            return totalSeconds > 0 ? 100 * part / totalSeconds : 0.0;
        };
        const auto time = [&](const char *label, double value) {
            row(label) << std::setw(9) << std::fixed << std::setprecision(3) << value << " s   "
                       << std::setprecision(1) << std::setw(5) << share(value) << "%\n";
        };

        std::cout << std::setfill('-') << std::setw(RULE_W) << "" << std::setfill(' ') << "\n";

        row("Steps run") << std::setw(9) << stepsRun << " of " << setup_.steps << "\n";
        row("Total time") << std::setw(9) << std::fixed << std::setprecision(3)
                          << totalSeconds << " s\n";
        time("  timestep", stepSeconds);
        time("  output", outputSeconds);
        time("  other", other);
        row("Performance") << std::setw(9) << std::setprecision(3)
                           << (stepSeconds > 0 ? updates / stepSeconds / 1e6 : 0.0)
                           << " MLUPS\n" << std::defaultfloat;
    }

private:
    static constexpr int LABEL_W = 16;
    static constexpr int NAME_W = 14;
    static constexpr int STEP_W = 18;
    static constexpr int COL_W = 15;
    static constexpr int RULE_W = 2 + STEP_W + 2 * COL_W;
    static constexpr int MEM_RULE_W = 33;

    static std::ostream &row(const char *label)
    {
        return std::cout << "  " << std::left << std::setw(LABEL_W) << label << std::right;
    }

    // 2097152 -> "2,097,152"
    static std::string grouped(size_t value)
    {
        std::string s = std::to_string(value);
        for (int i = static_cast<int>(s.size()) - 3; i > 0; i -= 3) s.insert(i, ",");
        return s;
    }

    static std::string clock(double totalSeconds)
    {
        const long t = static_cast<long>(totalSeconds + 0.5);
        char buffer[32];

        if (t >= 3600) snprintf(buffer, sizeof buffer, "%ldh%02ldm", t / 3600, (t % 3600) / 60);
        else if (t >= 60) snprintf(buffer, sizeof buffer, "%ldm%02lds", t / 60, t % 60);
        else snprintf(buffer, sizeof buffer, "%lds", t);

        return buffer;
    }

    const Case &setup_;
};

#endif
