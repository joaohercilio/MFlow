#ifndef MFLOW_PROBES_HPP
#define MFLOW_PROBES_HPP

#include "core/Index.hpp"
#include "core/Lattice.hpp"
#include "output/QuantityFile.hpp"

#include <string>
#include <vector>

constexpr int PROBE_VALUES = 4;


/**
 * @brief One named point of the domain to collect data
 */
struct Probe
{
    std::string name;
    int x = 0, y = 0, z = 0;
};


__global__ void sampleProbes(const dfloat *mom, const int *coords, dfloat *out, int count)
{
    const int i = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) +
                  static_cast<int>(threadIdx.x);
    if (i >= count) return;

    const int x = coords[3 * i + 0], y = coords[3 * i + 1], z = coords[3 * i + 2];

    out[PROBE_VALUES * i] = RHO_0 + mom[idxMomGlobal(x, y, z, M_RHO_INDEX)];

    #pragma unroll
    for (int d = 0; d < 3; ++d)
        out[PROBE_VALUES * i + 1 + d] = mom[idxMomGlobal(x, y, z, M_UX_INDEX + d)] / SCALE_U;
}

class ProbeLog
{
public:
    static constexpr const char *name = "probes";

    void open(const std::filesystem::path &directory, const std::vector<Probe> &probes,
              int resumeStep)
    {
        files_ = std::vector<QuantityFile>(probes.size());

        for (size_t i = 0; i < probes.size(); ++i) {
            files_[i].open(directory, probes[i].name, resumeStep);
            if (!files_[i].needsHeader()) continue;

            files_[i].stream() << "# density and velocity at (" << probes[i].x << ", "
                               << probes[i].y << ", " << probes[i].z << "), lattice units\n"
                               << "# step  rho  ux  uy  uz\n";
        }
    }

    void write(int step, const std::vector<dfloat> &values)
    {
        for (size_t i = 0; i < files_.size(); ++i) {
            if (!files_[i].isOpen()) continue;

            files_[i].row(step);
            for (int v = 0; v < PROBE_VALUES; ++v)
                files_[i].stream() << " " << values[PROBE_VALUES * i + v];
            files_[i].endRow();
        }
    }

private:
    std::vector<QuantityFile> files_;
};

#endif //MFLOW_PROBES_HPP
