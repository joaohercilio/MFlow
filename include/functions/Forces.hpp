#ifndef MFLOW_FORCES_HPP
#define MFLOW_FORCES_HPP

#include "core/Fields.hpp"
#include "core/Index.hpp"
#include "lbm/Moments.hpp"
#include "functions/Reduction.hpp"

#include <string>


constexpr int FORCES_SUMS = 3;


struct RegionForce
{
    double x = 0.0, y = 0.0, z = 0.0;
};


__global__ __launch_bounds__(BLOCK_NODES)
void reduceForces(Fields f, double *partial, int target)
{
    __shared__ double s[BLOCK_NODES];

    const int tx = threadIdx.x, ty = threadIdx.y, tz = threadIdx.z;
    const int bx = blockIdx.x, by = blockIdx.y, bz = blockIdx.z;
    const int tid = tx + BLOCK_SIZE_X * (ty + BLOCK_SIZE_Y * tz);

    double v[FORCES_SUMS] = {0.0};

    const size_t node = idxScalarBlock(tx, ty, tz, bx, by, bz);

    // a node on a prescribed face is a wet boundary node, not a fluid node
    // exchanging momentum with a solid across a link
    int face[3];
    boundaryNormal(face, bx * BLOCK_SIZE_X + tx, by * BLOCK_SIZE_Y + ty,
                   bz * BLOCK_SIZE_Z + tz);
    const bool onFace = face[0] || face[1] || face[2];

    if (f.regionId[node] == REGION_FLUID && !onFace && !f.bulk[node]) {
        const dfloat drho = f.mom[idxMom(tx, ty, tz, M_RHO_INDEX, bx, by, bz)];

        dfloat pop[Q];
        reconstructPops(pop, drho,
            f.mom[idxMom(tx, ty, tz, M_UX_INDEX,  bx, by, bz)],
            f.mom[idxMom(tx, ty, tz, M_UY_INDEX,  bx, by, bz)],
            f.mom[idxMom(tx, ty, tz, M_UZ_INDEX,  bx, by, bz)],
            f.mom[idxMom(tx, ty, tz, M_MXX_INDEX, bx, by, bz)],
            f.mom[idxMom(tx, ty, tz, M_MXY_INDEX, bx, by, bz)],
            f.mom[idxMom(tx, ty, tz, M_MXZ_INDEX, bx, by, bz)],
            f.mom[idxMom(tx, ty, tz, M_MYY_INDEX, bx, by, bz)],
            f.mom[idxMom(tx, ty, tz, M_MYZ_INDEX, bx, by, bz)],
            f.mom[idxMom(tx, ty, tz, M_MZZ_INDEX, bx, by, bz)]);

        const int gx = bx * BLOCK_SIZE_X + tx;
        const int gy = by * BLOCK_SIZE_Y + ty;
        const int gz = bz * BLOCK_SIZE_Z + tz;

        #pragma unroll
        for (int j = 1; j < Q; ++j) {
            const int nx = (gx + lattice_speed(j, 0) + NX) % NX;
            const int ny = (gy + lattice_speed(j, 1) + NY) % NY;
            const int nz = (gz + lattice_speed(j, 2) + NZ) % NZ;

            if (f.regionId[idxScalarGlobal(nx, ny, nz)] != target) continue;

            const double link = 2.0 * (static_cast<double>(pop[j]) + weight(j));

            v[0] += lattice_speed(j, 0) * link;
            v[1] += lattice_speed(j, 1) * link;
            v[2] += lattice_speed(j, 2) * link;
        }
    }

    reducePartials(v, s, partial, FORCES_SUMS, tid, idxBlock(bx, by, bz));
}


inline RegionForce gatherForces(const std::vector<double> &partial)
{
    RegionForce f;

    f.x = sumPartials(partial, FORCES_SUMS, 0);
    f.y = sumPartials(partial, FORCES_SUMS, 1);
    f.z = sumPartials(partial, FORCES_SUMS, 2);

    return f;
}


class ForcesLog
{
public:

    static constexpr const char *name = "forces";

    void open(const std::filesystem::path &directory, const std::vector<int> &regions,
              const std::vector<std::string> &names, int resumeStep = -1)
    {
        file_.open(directory, name, resumeStep);
        if (!file_.needsHeader()) return;

        file_.stream() << "# step";
        for (const int r : regions)
            file_.stream() << "  " << names[r] << ".fx  " << names[r] << ".fy  "
                           << names[r] << ".fz";
        file_.stream() << "\n";
    }

    void write(int step, const std::vector<RegionForce> &forces)
    {
        if (!file_.isOpen()) return;

        auto &out = file_.row(step);
        for (const auto &f : forces) out << " " << f.x << " " << f.y << " " << f.z;
        file_.endRow();
    }

private:
    QuantityFile file_;
};

#endif
