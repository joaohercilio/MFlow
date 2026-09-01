#ifndef MRLBM_TURBULENCE_HPP_
#define MRLBM_TURBULENCE_HPP_

#include "core/Domain.hpp"
#include "core/Fields.hpp"
#include "core/Index.hpp"
#include "core/Lattice.hpp"
#include "functions/Reduction.hpp"

constexpr int TURBULENCE_SUMS = 2;

constexpr int TURBULENCE_SLOTS = TURBULENCE_SUMS + 1;


struct Turbulence
{
    double kineticEnergy = 0.0;
    double dissipation = 0.0;
};


__global__ __launch_bounds__(BLOCK_NODES)
void reduceTurbulence(Fields f, double *partial)
{
    __shared__ double s[BLOCK_NODES];

    const int tx = threadIdx.x, ty = threadIdx.y, tz = threadIdx.z;
    const int bx = blockIdx.x, by = blockIdx.y, bz = blockIdx.z;
    const int tid = tx + BLOCK_SIZE_X * (ty + BLOCK_SIZE_Y * tz);
    const size_t block = idxBlock(bx, by, bz);

    double v[TURBULENCE_SUMS] = {0.0};
    double peak = 0.0;

    const size_t node = idxScalarBlock(tx, ty, tz, bx, by, bz);

    if (NODE_KIND[f.regionId[node]] != NODE_SOLID) {
        const double drho = f.mom[idxMom(tx, ty, tz, M_RHO_INDEX, bx, by, bz)];
        const double rho = RHO_0 + drho;

        const double ux_t30 = f.mom[idxMom(tx, ty, tz, M_UX_INDEX, bx, by, bz)];
        const double uy_t30 = f.mom[idxMom(tx, ty, tz, M_UY_INDEX, bx, by, bz)];
        const double uz_t30 = f.mom[idxMom(tx, ty, tz, M_UZ_INDEX, bx, by, bz)];

        const double ux = ux_t30 / SCALE_U, uy = uy_t30 / SCALE_U, uz = uz_t30 / SCALE_U;
        const double uu = ux * ux + uy * uy + uz * uz;

        v[0] = 0.5 * rho * uu;
        peak = sqrt(uu);

        const double m_xx = f.mom[idxMom(tx, ty, tz, M_MXX_INDEX, bx, by, bz)];
        const double m_xy = f.mom[idxMom(tx, ty, tz, M_MXY_INDEX, bx, by, bz)];
        const double m_xz = f.mom[idxMom(tx, ty, tz, M_MXZ_INDEX, bx, by, bz)];
        const double m_yy = f.mom[idxMom(tx, ty, tz, M_MYY_INDEX, bx, by, bz)];
        const double m_yz = f.mom[idxMom(tx, ty, tz, M_MYZ_INDEX, bx, by, bz)];
        const double m_zz = f.mom[idxMom(tx, ty, tz, M_MZZ_INDEX, bx, by, bz)];

        const double scale = rho / (as2 * as2);

        double pi[3][3];
        pi[0][0] = scale * (2.0 * m_xx - ux_t30 * ux_t30);
        pi[1][1] = scale * (2.0 * m_yy - uy_t30 * uy_t30);
        pi[2][2] = scale * (2.0 * m_zz - uz_t30 * uz_t30);
        pi[0][1] = pi[1][0] = scale * (m_xy - ux_t30 * uy_t30);
        pi[0][2] = pi[2][0] = scale * (m_xz - ux_t30 * uz_t30);
        pi[1][2] = pi[2][1] = scale * (m_yz - uy_t30 * uz_t30);

        const double nu = cs2 * (TAU - 0.5);
        const double factor = -1.0 / (2.0 * rho * cs2 * (TAU - 1.0));

        double ss = 0.0;
        #pragma unroll
        for (int a = 0; a < 3; ++a)
            #pragma unroll
            for (int b = 0; b < 3; ++b) {
                const double sab = factor * pi[a][b];
                ss += sab * sab;
            }

        v[1] = 2.0 * nu * ss;
    }

    reducePartials(v, s, partial, TURBULENCE_SLOTS, tid, block);

    s[tid] = peak;
    reduceMax(s, tid);
    if (tid == 0) partial[block * TURBULENCE_SLOTS + TURBULENCE_SUMS] = s[0];
}


inline Turbulence gatherTurbulence(const std::vector<double> &partial)
{
    Turbulence t;

    t.kineticEnergy = sumPartials(partial, TURBULENCE_SLOTS, 0);
    t.dissipation   = sumPartials(partial, TURBULENCE_SLOTS, 1);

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

        file_.stream() << "# step  kineticEnergy  dissipation\n";
    }

    void write(int step, const Turbulence &t)
    {
        if (!file_.isOpen()) return;

        file_.row(step) << " " << t.kineticEnergy << " " << t.dissipation;
        file_.stream() << std::defaultfloat;
        file_.endRow();
    }

private:
    QuantityFile file_;
};

#endif
