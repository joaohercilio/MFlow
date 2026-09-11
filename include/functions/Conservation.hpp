#ifndef MFLOW_CONSERVATION_HPP
#define MFLOW_CONSERVATION_HPP

#include "core/Domain.hpp"
#include "core/Fields.hpp"
#include "core/Index.hpp"
#include "core/Lattice.hpp"
#include "functions/Reduction.hpp"
#include "output/QuantityFile.hpp"

constexpr int CONSERVATION_SUMS = 4;

struct Conservation
{
    double mass = 0.0;
    double px = 0.0, py = 0.0, pz = 0.0;
};

__global__ __launch_bounds__(BLOCK_NODES)
void reduceConservation(Fields f, double *partial)
{
    __shared__ double s[BLOCK_NODES];

    const int tx = threadIdx.x, ty = threadIdx.y, tz = threadIdx.z;
    const int bx = blockIdx.x, by = blockIdx.y, bz = blockIdx.z;
    const int tid = tx + BLOCK_SIZE_X * (ty + BLOCK_SIZE_Y * tz);

    double v[CONSERVATION_SUMS] = {0.0};

    const double rho = RHO_0 + f.mom[idxMom(tx, ty, tz, M_RHO_INDEX, bx, by, bz)];

    v[0] = rho;
    v[1] = rho * f.mom[idxMom(tx, ty, tz, M_UX_INDEX, bx, by, bz)] / SCALE_U;
    v[2] = rho * f.mom[idxMom(tx, ty, tz, M_UY_INDEX, bx, by, bz)] / SCALE_U;
    v[3] = rho * f.mom[idxMom(tx, ty, tz, M_UZ_INDEX, bx, by, bz)] / SCALE_U;

    reducePartials(v, s, partial, CONSERVATION_SUMS, tid, idxBlock(bx, by, bz));
}

inline Conservation gatherConservation(const std::vector<double> &partial)
{
    Conservation c;

    c.mass  = sumPartials(partial, CONSERVATION_SUMS, 0);
    c.px    = sumPartials(partial, CONSERVATION_SUMS, 1);
    c.py    = sumPartials(partial, CONSERVATION_SUMS, 2);
    c.pz    = sumPartials(partial, CONSERVATION_SUMS, 3);

    return c;
}

class ConservationLog
{
public:
    static constexpr const char *name = "conservation";

    void open(const std::filesystem::path &directory, int resumeStep = -1)
    {
        file_.open(directory, name, resumeStep);
        if (!file_.needsHeader()) return;

        file_.stream() << "# step  mass  px  py  pz \n";
    }

    void write(int step, const Conservation &c)
    {
        if (!file_.isOpen()) return;

        file_.row(step) << " " << c.mass << " " << c.px << " " << c.py << " " << c.pz;
        file_.endRow();
    }

private:
    QuantityFile file_;
};

#endif
