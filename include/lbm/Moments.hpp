#ifndef MFLOW_MOMENTS_HPP
#define MFLOW_MOMENTS_HPP

#include "core/Domain.hpp"
#include "core/Fields.hpp"
#include "core/Index.hpp"

/**
 * @brief Reconstructs the 19 populations from the moments
 */
__device__ __forceinline__
void reconstructPops(dfloat *pop, dfloat drho,
                     dfloat ux_t30, dfloat uy_t30, dfloat uz_t30,
                     dfloat m_xx_t45, dfloat m_xy_t90, dfloat m_xz_t90,
                     dfloat m_yy_t45, dfloat m_yz_t90, dfloat m_zz_t45)
{
    const dfloat rho   = RHO_0 + drho;
    const dfloat pics2 = -cs2 * (m_xx_t45 + m_yy_t45 + m_zz_t45);

    #define RECON(w, br) ((w) * drho + rho * (w) * (br))

    pop[ 0] = RECON(W0, pics2);
    pop[ 1] = RECON(W1, pics2 + ux_t30 + m_xx_t45);
    pop[ 2] = RECON(W1, pics2 - ux_t30 + m_xx_t45);
    pop[ 3] = RECON(W1, pics2 + uy_t30 + m_yy_t45);
    pop[ 4] = RECON(W1, pics2 - uy_t30 + m_yy_t45);
    pop[ 5] = RECON(W1, pics2 + uz_t30 + m_zz_t45);
    pop[ 6] = RECON(W1, pics2 - uz_t30 + m_zz_t45);
    pop[ 7] = RECON(W2, pics2 + ux_t30 + uy_t30 + m_xx_t45 + m_yy_t45 + m_xy_t90);
    pop[ 8] = RECON(W2, pics2 - ux_t30 - uy_t30 + m_xx_t45 + m_yy_t45 + m_xy_t90);
    pop[ 9] = RECON(W2, pics2 + ux_t30 + uz_t30 + m_xx_t45 + m_zz_t45 + m_xz_t90);
    pop[10] = RECON(W2, pics2 - ux_t30 - uz_t30 + m_xx_t45 + m_zz_t45 + m_xz_t90);
    pop[11] = RECON(W2, pics2 + uy_t30 + uz_t30 + m_yy_t45 + m_zz_t45 + m_yz_t90);
    pop[12] = RECON(W2, pics2 - uy_t30 - uz_t30 + m_yy_t45 + m_zz_t45 + m_yz_t90);
    pop[13] = RECON(W2, pics2 + ux_t30 - uy_t30 + m_xx_t45 + m_yy_t45 - m_xy_t90);
    pop[14] = RECON(W2, pics2 - ux_t30 + uy_t30 + m_xx_t45 + m_yy_t45 - m_xy_t90);
    pop[15] = RECON(W2, pics2 + ux_t30 - uz_t30 + m_xx_t45 + m_zz_t45 - m_xz_t90);
    pop[16] = RECON(W2, pics2 - ux_t30 + uz_t30 + m_xx_t45 + m_zz_t45 - m_xz_t90);
    pop[17] = RECON(W2, pics2 + uy_t30 - uz_t30 + m_yy_t45 + m_zz_t45 - m_yz_t90);
    pop[18] = RECON(W2, pics2 - uy_t30 + uz_t30 + m_yy_t45 + m_zz_t45 - m_yz_t90);
}


/**
 * @brief Reconstructs the populations from the moments in storage order
 */
__device__ __forceinline__
void reconstructPops(dfloat *pop, const dfloat *m)
{
    reconstructPops(pop, m[M_RHO_INDEX], m[M_UX_INDEX], m[M_UY_INDEX], m[M_UZ_INDEX],
                    m[M_MXX_INDEX], m[M_MXY_INDEX], m[M_MXZ_INDEX],
                    m[M_MYY_INDEX], m[M_MYZ_INDEX], m[M_MZZ_INDEX]);
}


/**
 * @brief Compute the 10 moments from the 19 populations
 */
__device__ __forceinline__
void computeMoments(const dfloat *pop, dfloat &drho,
                    dfloat &ux_t30, dfloat &uy_t30, dfloat &uz_t30,
                    dfloat &m_xx_t45, dfloat &m_xy_t90, dfloat &m_xz_t90,
                    dfloat &m_yy_t45, dfloat &m_yz_t90, dfloat &m_zz_t45)
{
    constexpr int X = 0, Y = 1, Z = 2, XY = 3, XZ = 4, YZ = 5, XmY = 6, XmZ = 7, YmZ = 8;

    dfloat sum[9], diff[9];

    #pragma unroll
    for (int k = 0; k < 9; ++k) {
        sum[k]  = pop[2 * k + 1] + pop[2 * k + 2];
        diff[k] = pop[2 * k + 1] - pop[2 * k + 2];
    }

    drho = ((sum[X] + sum[Y]) + (sum[Z] + sum[XY]))
         + ((sum[XZ] + sum[YZ]) + (sum[XmY] + sum[XmZ]))
         + (sum[YmZ] + pop[0]);

    const dfloat invRho = dfloat(1) / (RHO_0 + drho);

    ux_t30 = as2 * invRho * (((diff[X] + diff[XY]) + (diff[XZ] + diff[XmY]))
                           + diff[XmZ]);
    uy_t30 = as2 * invRho * (((diff[Y] + diff[XY]) + (diff[YZ] - diff[XmY]))
                           + diff[YmZ]);
    uz_t30 = as2 * invRho * (((diff[Z] + diff[XZ]) + (diff[YZ] - diff[XmZ]))
                           - diff[YmZ]);

    const dfloat Sxx = ((sum[X] + sum[XY]) + (sum[XZ] + sum[XmY])) + sum[XmZ];
    const dfloat Syy = ((sum[Y] + sum[XY]) + (sum[YZ] + sum[XmY])) + sum[YmZ];
    const dfloat Szz = ((sum[Z] + sum[XZ]) + (sum[YZ] + sum[XmZ])) + sum[YmZ];

    m_xx_t45 = SCALE_MAA * invRho * (Sxx - cs2 * drho);
    m_yy_t45 = SCALE_MAA * invRho * (Syy - cs2 * drho);
    m_zz_t45 = SCALE_MAA * invRho * (Szz - cs2 * drho);

    m_xy_t90 = SCALE_MAB * invRho * (sum[XY] - sum[XmY]);
    m_xz_t90 = SCALE_MAB * invRho * (sum[XZ] - sum[XmZ]);
    m_yz_t90 = SCALE_MAB * invRho * (sum[YZ] - sum[YmZ]);
}


/**
 * @brief Strain rate of a node from its stored (post-collision) moments
 *
 * The non-equilibrium second moment, scaled back by the collision, gives
 * S_ab = -Pi_ab^neq / (2 rho cs2 (tau - 1)); rho cancels against the one in
 * Pi_ab = rho m_ab / as2^2. Needs tau != 1.
 *
 * @param m the ten moments in storage order, M_RHO_INDEX .. M_MZZ_INDEX
 * @param s receives the six components, in the order xx, yy, zz, xy, xz, yz
 */
__host__ __device__ __forceinline__
void strainRate(const dfloat *m, double *s)
{
    const double ux = m[M_UX_INDEX], uy = m[M_UY_INDEX], uz = m[M_UZ_INDEX];
    const double factor = -1.0 / (as2 * as2 * 2.0 * cs2 * (TAU - 1.0));

    s[0] = factor * (2.0 * m[M_MXX_INDEX] - ux * ux);
    s[1] = factor * (2.0 * m[M_MYY_INDEX] - uy * uy);
    s[2] = factor * (2.0 * m[M_MZZ_INDEX] - uz * uz);
    s[3] = factor * (m[M_MXY_INDEX] - ux * uy);
    s[4] = factor * (m[M_MXZ_INDEX] - ux * uz);
    s[5] = factor * (m[M_MYZ_INDEX] - uy * uz);
}


/**
 * @brief Reads the ten moments of one node into an array
 */
__device__ __forceinline__
void loadMoments(const Fields &f, int tx, int ty, int tz, int bx, int by, int bz, dfloat *m)
{
    #pragma unroll
    for (int k = 0; k < NUM_MOMENTS; ++k)
        m[k] = f.mom[idxMom(tx, ty, tz, k, bx, by, bz)];
}

#endif //MFLOW_MOMENTS_HPP
