#ifndef MFLOW_TURBULENCE_HPP
#define MFLOW_TURBULENCE_HPP

#include "core/Domain.hpp"
#include "core/Fields.hpp"
#include "core/Index.hpp"
#include "core/Lattice.hpp"
#include "functions/Reduction.hpp"
#include "output/QuantityFile.hpp"
#include "lbm/Moments.hpp"

constexpr int TURBULENCE_SUMS = 9;


struct Turbulence
{
    double kineticEnergy = 0.0;
    double dissipation = 0.0;
    /** Power injected by the body force, <F.u> */
    double injection = 0.0;
    /** Reynolds stresses rho u_i u_j, in the order xx, yy, zz, xy, xz, yz */
    double stress[6] = {0.0};
};


__global__ __launch_bounds__(BLOCK_NODES)
void reduceTurbulence(Fields f, double *partial, Force force)
{
    __shared__ double s[BLOCK_NODES];

    const int tx = threadIdx.x, ty = threadIdx.y, tz = threadIdx.z;
    const int bx = blockIdx.x, by = blockIdx.y, bz = blockIdx.z;
    const int tid = tx + BLOCK_SIZE_X * (ty + BLOCK_SIZE_Y * tz);
    const size_t block = idxBlock(bx, by, bz);

    double v[TURBULENCE_SUMS] = {0.0};

    {
        dfloat m[NUM_MOMENTS];
        loadMoments(f, tx, ty, tz, bx, by, bz, m);

        const double rho = RHO_0 + static_cast<double>(m[M_RHO_INDEX]);
        const double ux = static_cast<double>(m[M_UX_INDEX]) / SCALE_U;
        const double uy = static_cast<double>(m[M_UY_INDEX]) / SCALE_U;
        const double uz = static_cast<double>(m[M_UZ_INDEX]) / SCALE_U;
        const double uu = ux * ux + uy * uy + uz * uz;

        v[0] = 0.5 * rho * uu;

        v[2] = rho * ux * ux;
        v[3] = rho * uy * uy;
        v[4] = rho * uz * uz;
        v[5] = rho * ux * uy;
        v[6] = rho * ux * uz;
        v[7] = rho * uy * uz;

        if (f.forceField) {
            force.x_t30 = f.forceField[idxForce(tx, ty, tz, 0, bx, by, bz)];
            force.y_t30 = f.forceField[idxForce(tx, ty, tz, 1, bx, by, bz)];
            force.z_t30 = f.forceField[idxForce(tx, ty, tz, 2, bx, by, bz)];
        }

        v[8] = (force.x_t30 * ux + force.y_t30 * uy + force.z_t30 * uz) / SCALE_U;

        double sab[6];
        strainRate(m, sab);

        // s_ab s_ab with the off-diagonal pairs counted twice
        const double ss = sab[0] * sab[0] + sab[1] * sab[1] + sab[2] * sab[2]
                        + 2.0 * (sab[3] * sab[3] + sab[4] * sab[4] + sab[5] * sab[5]);

        const double nu = cs2 * (TAU - 0.5);
        v[1] = 2.0 * nu * ss;
    }

    reducePartials(v, s, partial, TURBULENCE_SUMS, tid, block);
}


inline Turbulence gatherTurbulence(const std::vector<double> &partial)
{
    Turbulence t;

    t.kineticEnergy = sumPartials(partial, TURBULENCE_SUMS, 0);
    t.dissipation   = sumPartials(partial, TURBULENCE_SUMS, 1);
    t.injection     = sumPartials(partial, TURBULENCE_SUMS, 8);

    for (int k = 0; k < 6; ++k)
        t.stress[k] = sumPartials(partial, TURBULENCE_SUMS, 2 + k);

    return t;
}

class TurbulenceLog
{
public:

    static constexpr const char *name = "turbulence";

    void open(const std::filesystem::path &directory, int resumeStep = -1)
    {
        file_.open(directory, name, resumeStep);
        if (!file_.needsHeader()) return;

        file_.stream() << "# step  kineticEnergy  dissipation  injection"
                          "  Rxx  Ryy  Rzz  Rxy  Rxz  Ryz\n";
    }

    void write(int step, const Turbulence &t)
    {
        if (!file_.isOpen()) return;

        file_.row(step) << " " << t.kineticEnergy << " " << t.dissipation
                        << " " << t.injection;
        for (const double r : t.stress) file_.stream() << " " << r;
        file_.stream() << std::defaultfloat;
        file_.endRow();
    }

private:
    QuantityFile file_;
};

#endif
