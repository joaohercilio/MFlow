#ifndef MFLOW_BOUNDARY_HPP
#define MFLOW_BOUNDARY_HPP


#include "core/Fields.hpp"
#include "core/Index.hpp"


/**
 * @brief Applies half-way bounce-back to the populations coming from a solid
 */
__device__ __forceinline__
void applyBoundary(dfloat *pop, const dfloat *s_pop, const Fields &f,
                   int tx, int ty, int tz, int bx, int by, int bz)
{
    const int gx = bx * BLOCK_SIZE_X + tx;
    const int gy = by * BLOCK_SIZE_Y + ty;
    const int gz = bz * BLOCK_SIZE_Z + tz;

    #pragma unroll
    for (int i = 1; i < Q; ++i) {
        const int sx = (gx - lattice_speed(i, 0) + NX) % NX;
        const int sy = (gy - lattice_speed(i, 1) + NY) % NY;
        const int sz = (gz - lattice_speed(i, 2) + NZ) % NZ;

        const size_t src = idxScalarGlobal(sx, sy, sz);
        if (NODE_KIND[f.regionId[src]] != NODE_SOLID) continue;

        const int opposite = (i & 1) ? i + 1 : i - 1;

        pop[i] = s_pop[idxPopBlock(tx, ty, tz, opposite - 1)];
    }
}


/**
 * @brief The modified delta of Hegele et al. (2018), Appendix A
 */
__device__ __forceinline__
dfloat orientDelta(int l)
{
    return l == 0 ? dfloat(1) : dfloat(0);
}


/**
 * @brief Coefficient P^(1)_pqr of Eq. (A6)
 */
__device__ __forceinline__
dfloat coefP1(const int *l, int p, int q, int r)
{
    const dfloat dp = orientDelta(l[p]);
    const dfloat dq = orientDelta(l[q]);
    const dfloat dr = orientDelta(l[r]);

    return dfloat(-1.0 / 12.0)
         + dfloat(2.0 / 27.0) * dp
         + dfloat(1.0 / 54.0) * dp * (dq + dr)
         - dfloat(1.0 / 108.0) * (dq + dr + dq * dr);
}


/**
 * @brief Coefficient Q^(1)_pq of Eq. (A14)
 */
__device__ __forceinline__
dfloat coefQ1(const int *l, int p, int q)
{
    return dfloat(1.0 / 36.0) * l[p] * l[q];
}


/**
 * @brief Coefficient Q^(u)_pq of Eq. (A15)
 */
__device__ __forceinline__
dfloat coefQu(const int *l, int p, int q)
{
    return dfloat(1.0 / 12.0) * (dfloat(1) + orientDelta(l[p])) * l[q];
}


/**
 * @brief Coefficient Q^(m)_pq of Eq. (A16)
 */
__device__ __forceinline__
dfloat coefQm(const int *l, int p, int q)
{
    return dfloat(0.25) * (dfloat(1) + orientDelta(l[p])) * (dfloat(1) + orientDelta(l[q]));
}


/**
 * @brief Coefficient R^(1) of Eq. (A20), symmetric in its three axes
 */
__device__ __forceinline__
dfloat coefR1(const int *l)
{
    const dfloat d0 = orientDelta(l[0]);
    const dfloat d1 = orientDelta(l[1]);
    const dfloat d2 = orientDelta(l[2]);

    return dfloat(7.0 / 12.0)
         + dfloat(1.0 / 9.0) * (d0 + d1 + d2)
         + dfloat(1.0 / 36.0) * (d0 * d1 + d0 * d2 + d1 * d2);
}


/**
 * @brief Coefficient R^(u)_pqr of Eq. (A21)
 */
__device__ __forceinline__
dfloat coefRu(const int *l, int p, int q, int r)
{
    return dfloat(-1.0 / 3.0) * l[p] * (dfloat(1) + dfloat(0.25) * (l[q] + l[r]));
}


/**
 * @brief The axes of one off-diagonal moment
 */
__device__ __forceinline__
int pairAxis(int j, int slot)
{
    constexpr int A[3][3] = {{0, 1, 2}, {0, 2, 1}, {1, 2, 0}};

    return A[j][slot];
}


/**
 * @brief Whether a population arrives from a fluid site, defining the set Is
 */
__device__ __forceinline__
bool isIncoming(int i, const int *l)
{
    #pragma unroll
    for (int k = 0; k < 3; ++k)
        if (l[k] != 0 && lattice_speed(i, k) * l[k] < 0) return false;

    return true;
}


/**
 * @brief Whether an off-diagonal moment is left as an unknown by the IRBC rule
 */
__device__ __forceinline__
bool isSolved(int j, const int *l)
{
    const int p = pairAxis(j, 0), q = pairAxis(j, 1);

    #pragma unroll
    for (int k = 0; k < 3; ++k)
        if (l[k] != 0 && k != p && k != q) return false;

    return true;
}


/**
 * @brief The part of Eq. (A13) that multiplies the density
 */
__device__ __forceinline__
dfloat pairSource(const int *l, const dfloat *u, int j)
{
    const int p = pairAxis(j, 0), q = pairAxis(j, 1), r = pairAxis(j, 2);

    return coefQ1(l, p, q) + u[p] * coefQu(l, p, q) + u[q] * coefQu(l, q, p)
         + dfloat(1.0 / 12.0) * l[p] * l[q] * (u[p] * u[p] + u[q] * u[q])
         - dfloat(1.0 / 24.0) * l[p] * l[q] * u[r] * u[r];
}


/**
 * @brief Solves Eq. (A19) for the density of an impermeable boundary node
 */
__device__ __forceinline__
dfloat wallDensity(const int *l, const dfloat *u, dfloat rhoI, const dfloat *piI)
{
    constexpr dfloat as4 = as2 * as2;

    dfloat numer = rhoI;
    dfloat denom = coefR1(l);

    #pragma unroll
    for (int k = 0; k < 3; ++k) {
        const int q = (k + 1) % 3, r = (k + 2) % 3;

        denom += u[k] * coefRu(l, k, q, r)
               + dfloat(0.5) * as4 * u[k] * u[k] * coefP1(l, k, q, r);
    }

    #pragma unroll
    for (int j = 0; j < 3; ++j) {
        const int p = pairAxis(j, 0), q = pairAxis(j, 1);

        const dfloat q1 = coefQ1(l, p, q);
        const dfloat equilibrium = as4 * u[p] * u[q] * q1;

        if (!isSolved(j, l)) {
            denom += equilibrium;
            continue;
        }

        const dfloat b = (dfloat(1) - OMEGA) * as4 * q1 / coefQm(l, p, q);

        denom += OMEGA * equilibrium - b * pairSource(l, u, j);
        numer -= b * piI[j];
    }

    return numer / denom;
}


/**
 * @brief Works out which planes a boundary node lies on
 */
__device__ __forceinline__
void boundaryNormal(int *l, int x, int y, int z)
{
    const int c[3] = {x, y, z};
    const int n[3] = {NX, NY, NZ};

    #pragma unroll
    for (int k = 0; k < 3; ++k)
        l[k] = c[k] == 0          ? DOMAIN_NORMAL[2 * k]
             : c[k] == n[k] - 1   ? DOMAIN_NORMAL[2 * k + 1]
                                  : 0;
}


/**
 * @brief Incompressible regularized boundary condition of Ferrari et al. (2024)
 */
__device__ __forceinline__
void applyDirichlet(const dfloat *pop, const dfloat *outer, const int *l, int region,
                    uint8_t nodeKind,
                    dfloat &drho, dfloat &ux_t30, dfloat &uy_t30, dfloat &uz_t30,
                    dfloat &m_xx_t45, dfloat &m_xy_t90, dfloat &m_xz_t90,
                    dfloat &m_yy_t45, dfloat &m_yz_t90, dfloat &m_zz_t45)
{
    const bool corner = (l[0] != 0) + (l[1] != 0) + (l[2] != 0) > 1;
    const bool outflow = !corner && nodeKind == NODE_OUTFLOW;

    constexpr dfloat invScale = dfloat(1) / SCALE_U;
    const dfloat scale = corner ? dfloat(0) : invScale;

    const dfloat u[3] = {
        scale * (outflow ? outer[1] : REGION_VELOCITY[3 * region + 0]),
        scale * (outflow ? outer[2] : REGION_VELOCITY[3 * region + 1]),
        scale * (outflow ? outer[3] : REGION_VELOCITY[3 * region + 2])};

    dfloat rhoI = dfloat(0);
    dfloat piI[3] = {dfloat(0), dfloat(0), dfloat(0)};

    #pragma unroll
    for (int i = 0; i < Q; ++i) {
        if (!isIncoming(i, l)) continue;

        const dfloat fi = pop[i] + weight(i);

        rhoI   += fi;
        piI[0] += fi * lattice_speed(i, 0) * lattice_speed(i, 1);
        piI[1] += fi * lattice_speed(i, 0) * lattice_speed(i, 2);
        piI[2] += fi * lattice_speed(i, 1) * lattice_speed(i, 2);
    }

    const dfloat rho = corner || nodeKind == NODE_DIRICHLET ? wallDensity(l, u, rhoI, piI)
                     : outflow                              ? RHO_0
                                                            : RHO_0 + outer[0];

    const dfloat invRho = dfloat(1) / rho;

    drho = rho - RHO_0;

    ux_t30 = SCALE_U * u[0];
    uy_t30 = SCALE_U * u[1];
    uz_t30 = SCALE_U * u[2];

    m_xx_t45 = SCALE_MAA * u[0] * u[0];
    m_yy_t45 = SCALE_MAA * u[1] * u[1];
    m_zz_t45 = SCALE_MAA * u[2] * u[2];

    dfloat m[3];

    #pragma unroll
    for (int j = 0; j < 3; ++j) {
        const int p = pairAxis(j, 0), q = pairAxis(j, 1);

        m[j] = isSolved(j, l)
             ? SCALE_MAB * invRho * (piI[j] - rho * pairSource(l, u, j)) / coefQm(l, p, q)
             : SCALE_MAB * u[p] * u[q];
    }

    m_xy_t90 = m[0];
    m_xz_t90 = m[1];
    m_yz_t90 = m[2];
}

#endif //MFLOW_BOUNDARY_HPP
