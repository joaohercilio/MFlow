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
        if (f.regionId[src] == REGION_FLUID) continue;

        const int opposite = (i & 1) ? i + 1 : i - 1;

        pop[i] = s_pop[idxPopBlock(tx, ty, tz, opposite - 1)];
    }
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
 * @brief The index of the off-diagonal moment on the p-q plane, inverting pairAxis
 */
__device__ __forceinline__
int pairIndex(int p, int q)
{
    return p + q - 1;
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
 * @brief Solves Eqs. (7) and (8) for the density of an impermeable boundary node
 *
 * The velocity of such a node never crosses the plane it sits on: a wall carries
 * none, a movingWall with a normal component is rejected when the case is read,
 * and applyDirichlet zeroes the velocity of every edge and corner. Each kind of
 * site then collapses to a closed form of its own.
 */
__device__ __forceinline__
dfloat wallDensity(const int *l, dfloat rhoI, const dfloat *rhoImabI)
{
    int axis[3], planes = 0;

    #pragma unroll
    for (int k = 0; k < 3; ++k)
        if (l[k] != 0) axis[planes++] = k;

    if (planes == 1) return dfloat(6.0 / 5.0) * rhoI;
    if (planes == 3) return dfloat(12.0 / 7.0) * rhoI;

    const int p = axis[0], q = axis[1];
    const dfloat mI = rhoImabI[pairIndex(p, q)];

    return dfloat(36) * (rhoI + l[p] * l[q] * (OMEGA - dfloat(1)) * mI) / (OMEGA + dfloat(24));
}


/**
 * @brief Incompressible regularized boundary condition of Ferrari et al. (2024)
 */
__device__ __forceinline__
void applyDirichlet(const dfloat *pop, const dfloat *outer, const int *l, int face,
                    uint8_t nodeKind,
                    dfloat &drho, dfloat &ux_t30, dfloat &uy_t30, dfloat &uz_t30,
                    dfloat &m_xx_t45, dfloat &m_xy_t90, dfloat &m_xz_t90,
                    dfloat &m_yy_t45, dfloat &m_yz_t90, dfloat &m_zz_t45)
{
    // In the streaming step, at a given boundary site, record the distribution
    // values propagating or arriving from the neighboring fluid sites (including
    // other boundary sites)

    const bool corner = (l[0] != 0) + (l[1] != 0) + (l[2] != 0) > 1;
    const bool outflow = !corner && nodeKind == NODE_OUTFLOW;

    constexpr dfloat invScale = dfloat(1) / SCALE_U;
    const dfloat scale = corner ? dfloat(0) : invScale;

    const dfloat u[3] = {
        scale * (outflow ? outer[1] : FACE_VELOCITY[3 * face + 0]),
        scale * (outflow ? outer[2] : FACE_VELOCITY[3 * face + 1]),
        scale * (outflow ? outer[3] : FACE_VELOCITY[3 * face + 2])};

    dfloat rhoI = dfloat(0);
    dfloat rhoImabI[3] = {dfloat(0), dfloat(0), dfloat(0)};

    // Compute the second-order moment as a sum over only the incoming
    // distribution values; the distribution values which would arrive from the
    // neighboring solid sites are not considered.
    #pragma unroll
    for (int i = 0; i < Q; ++i) {
        if (!isIncoming(i, l)) continue;

        const dfloat fi = pop[i] + weight(i);

        rhoI        += fi;
        rhoImabI[0] += fi * lattice_speed(i, 0) * lattice_speed(i, 1);
        rhoImabI[1] += fi * lattice_speed(i, 0) * lattice_speed(i, 2);
        rhoImabI[2] += fi * lattice_speed(i, 1) * lattice_speed(i, 2);
    }

    // Outflow: rho = RHO_0
    // Inflow:  rho = RHO_0 + outer[0]
    // Wall:    rho = IRBC
    const dfloat rho = corner || nodeKind == NODE_DIRICHLET ? wallDensity(l, rhoI, rhoImabI)
                     : outflow                              ? RHO_0
                                                            : RHO_0 + outer[0];

    const dfloat invRho = dfloat(1) / rho;

    drho = rho - RHO_0;

    ux_t30 = SCALE_U * u[0];
    uy_t30 = SCALE_U * u[1];
    uz_t30 = SCALE_U * u[2];

    // First modification of the incompressibility condition of
    // Ferrari et al. (2024): the diagonal moments are never solved for, taking
    // their equilibrium value. In the RBC (Hegele et al., 2018), they
    // are solved.
    m_xx_t45 = SCALE_MAA * u[0] * u[0];
    m_yy_t45 = SCALE_MAA * u[1] * u[1];
    m_zz_t45 = SCALE_MAA * u[2] * u[2];

    dfloat m[3];

    #pragma unroll
    for (int j = 0; j < 3; ++j) {
        const int p = pairAxis(j, 0), q = pairAxis(j, 1);

        // second modification of the IRBC: all moments that form a
        // vector with directions as  the same as its indexes that are
        // not perpendicular to the plane normal will also be equal to
        // second-order equilibrium moment.
        if (!isSolved(j, l)) {
            m[j] = SCALE_MAB * u[p] * u[q];
            continue;
        }

        // On an edge the two axes are both normals, and the plane carries no
        // velocity; on a face one is the normal and the other is tangential,
        // and only the tangential component sources the moment
        m[j] = l[p] != 0 && l[q] != 0
             ? SCALE_MAB * (dfloat(4) * invRho * rhoImabI[j]
                          - dfloat(1.0 / 9.0) * l[p] * l[q])
             : SCALE_MAB * (dfloat(2) * invRho * rhoImabI[j]
                          - dfloat(1.0 / 3.0) * (l[p] * u[q] + l[q] * u[p]));
    }

    m_xy_t90 = m[0];
    m_xz_t90 = m[1];
    m_yz_t90 = m[2];
}

#endif //MFLOW_BOUNDARY_HPP
