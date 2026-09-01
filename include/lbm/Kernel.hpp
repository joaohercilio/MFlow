#ifndef MRLBM_KERNEL_HPP_
#define MRLBM_KERNEL_HPP_


#include "lbm/Boundary.hpp"
#include "lbm/Collision.hpp"
#include "lbm/Moments.hpp"
#include "lbm/Streaming.hpp"


/**
 * @brief Writes the moments of the equilibrium state for a given density and velocity
 */
__device__ __forceinline__
void writeEquilibriumMoments(Fields f, int tx, int ty, int tz, int bx, int by, int bz,
                             dfloat drho, dfloat ux, dfloat uy, dfloat uz)
{
    f.mom[idxMom(tx, ty, tz, M_RHO_INDEX, bx, by, bz)] = drho;
    f.mom[idxMom(tx, ty, tz, M_UX_INDEX,  bx, by, bz)] = SCALE_U * ux;
    f.mom[idxMom(tx, ty, tz, M_UY_INDEX,  bx, by, bz)] = SCALE_U * uy;
    f.mom[idxMom(tx, ty, tz, M_UZ_INDEX,  bx, by, bz)] = SCALE_U * uz;
    f.mom[idxMom(tx, ty, tz, M_MXX_INDEX, bx, by, bz)] = SCALE_MAA * ux * ux;
    f.mom[idxMom(tx, ty, tz, M_MXY_INDEX, bx, by, bz)] = SCALE_MAB * ux * uy;
    f.mom[idxMom(tx, ty, tz, M_MXZ_INDEX, bx, by, bz)] = SCALE_MAB * ux * uz;
    f.mom[idxMom(tx, ty, tz, M_MYY_INDEX, bx, by, bz)] = SCALE_MAA * uy * uy;
    f.mom[idxMom(tx, ty, tz, M_MYZ_INDEX, bx, by, bz)] = SCALE_MAB * uy * uz;
    f.mom[idxMom(tx, ty, tz, M_MZZ_INDEX, bx, by, bz)] = SCALE_MAA * uz * uz;
}


/**
 * @brief Initialises the moments from a host-supplied field
 *
 * The field arrives one slab of block layers at a time, so @p field points at
 * the slab and not at the whole domain: the moments are addressed with the
 * global block layer @p bzOffset + blockIdx.z, the field with the local one.
 *
 * @param bzOffset index of the first block layer held by @p field
 */
__global__ __launch_bounds__(BLOCK_NODES)
void initField(Fields f, const float *field, int stride, int bzOffset)
{
    const int tx = threadIdx.x, ty = threadIdx.y, tz = threadIdx.z;
    const int bx = blockIdx.x, by = blockIdx.y, bz = blockIdx.z + bzOffset;

    const int x = bx * BLOCK_SIZE_X + tx;
    const int y = by * BLOCK_SIZE_Y + ty;
    const int z = blockIdx.z * BLOCK_SIZE_Z + tz;

    const size_t node = stride * ((static_cast<size_t>(z) * NY + y) * NX + x);

    writeEquilibriumMoments(f, tx, ty, tz, bx, by, bz,
                            field[node + 0] - RHO_0, field[node + 1],
                            field[node + 2], field[node + 3]);

    if (stride == 4) return;

    const dfloat diagonal = dfloat(-3) * (TAU - dfloat(1));
    const dfloat cross    = dfloat(-6) * (TAU - dfloat(1));
    const dfloat factor[6] = {diagonal, cross, cross, diagonal, cross, diagonal};

    // sum non equilibrium part
    #pragma unroll
    for (int k = 0; k < 6; ++k)
        f.mom[idxMom(tx, ty, tz, M_MXX_INDEX + k, bx, by, bz)] +=
            factor[k] * static_cast<dfloat>(field[node + 4 + k]);
}


/**
 * @brief Initialises the moments to a uniform state at rest density
 */
__global__ __launch_bounds__(BLOCK_NODES)
void initMoments(Fields f, dfloat ux, dfloat uy, dfloat uz)
{
    const int tx = threadIdx.x, ty = threadIdx.y, tz = threadIdx.z;
    const int bx = blockIdx.x, by = blockIdx.y, bz = blockIdx.z;

    writeEquilibriumMoments(f, tx, ty, tz, bx, by, bz, 0.0, ux, uy, uz);
}


/**
 * @brief Fills the face buffers for the first step
 */
__global__ __launch_bounds__(BLOCK_NODES)
void initGhost(Fields f, GhostBuffers ghost)
{
    const int tx = threadIdx.x, ty = threadIdx.y, tz = threadIdx.z;
    const int bx = blockIdx.x, by = blockIdx.y, bz = blockIdx.z;

    if (f.blockKind[idxBlock(bx, by, bz)] == BLOCK_SOLID) return;
    if (NODE_KIND[f.regionId[idxScalarBlock(tx, ty, tz, bx, by, bz)]] == NODE_SOLID) return;

    dfloat pop[Q];
    reconstructPops(pop,
        f.mom[idxMom(tx, ty, tz, M_RHO_INDEX, bx, by, bz)],
        f.mom[idxMom(tx, ty, tz, M_UX_INDEX,  bx, by, bz)],
        f.mom[idxMom(tx, ty, tz, M_UY_INDEX,  bx, by, bz)],
        f.mom[idxMom(tx, ty, tz, M_UZ_INDEX,  bx, by, bz)],
        f.mom[idxMom(tx, ty, tz, M_MXX_INDEX, bx, by, bz)],
        f.mom[idxMom(tx, ty, tz, M_MXY_INDEX, bx, by, bz)],
        f.mom[idxMom(tx, ty, tz, M_MXZ_INDEX, bx, by, bz)],
        f.mom[idxMom(tx, ty, tz, M_MYY_INDEX, bx, by, bz)],
        f.mom[idxMom(tx, ty, tz, M_MYZ_INDEX, bx, by, bz)],
        f.mom[idxMom(tx, ty, tz, M_MZZ_INDEX, bx, by, bz)]);

    ghostSave(ghost, pop, tx, ty, tz, bx, by, bz);
}


/**
 * @brief One LBM time step for one block
 */
template <bool OPEN>
__global__ __launch_bounds__(BLOCK_NODES, 2)
void lbmStep(Fields f, GhostBuffers gRead, GhostBuffers gWrite, Force force)
{
    const int tx = threadIdx.x, ty = threadIdx.y, tz = threadIdx.z;
    const int bx = blockIdx.x, by = blockIdx.y, bz = blockIdx.z;

    const uint8_t blockKind = f.blockKind[idxBlock(bx, by, bz)];
    if (blockKind == BLOCK_SOLID) return;

    __shared__ dfloat s_pop[SHARED_POP_COUNT];

    const size_t node = idxScalarBlock(tx, ty, tz, bx, by, bz);
    const int region = blockKind == BLOCK_BULK ? REGION_FLUID : f.regionId[node];
    const uint8_t nodeKind = NODE_KIND[region];

    dfloat drho     = f.mom[idxMom(tx, ty, tz, M_RHO_INDEX, bx, by, bz)];
    dfloat ux_t30   = f.mom[idxMom(tx, ty, tz, M_UX_INDEX,  bx, by, bz)];
    dfloat uy_t30   = f.mom[idxMom(tx, ty, tz, M_UY_INDEX,  bx, by, bz)];
    dfloat uz_t30   = f.mom[idxMom(tx, ty, tz, M_UZ_INDEX,  bx, by, bz)];
    dfloat m_xx_t45 = f.mom[idxMom(tx, ty, tz, M_MXX_INDEX, bx, by, bz)];
    dfloat m_xy_t90 = f.mom[idxMom(tx, ty, tz, M_MXY_INDEX, bx, by, bz)];
    dfloat m_xz_t90 = f.mom[idxMom(tx, ty, tz, M_MXZ_INDEX, bx, by, bz)];
    dfloat m_yy_t45 = f.mom[idxMom(tx, ty, tz, M_MYY_INDEX, bx, by, bz)];
    dfloat m_yz_t90 = f.mom[idxMom(tx, ty, tz, M_MYZ_INDEX, bx, by, bz)];
    dfloat m_zz_t45 = f.mom[idxMom(tx, ty, tz, M_MZZ_INDEX, bx, by, bz)];

    int l[3] = {0, 0, 0};
    if (nodeKind != NODE_FLUID && nodeKind != NODE_SOLID)
        boundaryNormal(l, bx * BLOCK_SIZE_X + tx, by * BLOCK_SIZE_Y + ty,
                       bz * BLOCK_SIZE_Z + tz);

    dfloat outer[4] = {static_cast<dfloat>(0), static_cast<dfloat>(0), static_cast<dfloat>(0), static_cast<dfloat>(0)};

    if constexpr (OPEN) {
        if (nodeKind == NODE_INFLOW || nodeKind == NODE_OUTFLOW) {
            const int ox = tx - l[0], oy = ty - l[1], oz = tz - l[2];

            #pragma unroll
            for (int k = 0; k < 4; ++k)
                outer[k] = f.mom[idxMom(ox, oy, oz, M_RHO_INDEX + k, bx, by, bz)];
        }
    }

    dfloat pop[Q];
    reconstructPops(pop, drho, ux_t30, uy_t30, uz_t30,
                    m_xx_t45, m_xy_t90, m_xz_t90, m_yy_t45, m_yz_t90, m_zz_t45);

    #pragma unroll
        for (int i = 1; i < Q; ++i)
            s_pop[idxPopBlock(tx, ty, tz, i - 1)] = pop[i];

    __syncthreads();

    streaming(pop, s_pop, tx, ty, tz);
    ghostLoad(gRead, pop, tx, ty, tz, bx, by, bz);

    if (nodeKind == NODE_SOLID) return;

    if (nodeKind == NODE_FLUID) {
        if (blockKind != BLOCK_BULK && !f.bulk[node])
            applyBoundary(pop, s_pop, f, tx, ty, tz, bx, by, bz);

        computeMoments(pop, drho,
            ux_t30, uy_t30, uz_t30,
            m_xx_t45, m_xy_t90, m_xz_t90,
            m_yy_t45, m_yz_t90, m_zz_t45);
    } else {
        applyDirichlet(pop, outer, l, region, nodeKind, drho,
            ux_t30, uy_t30, uz_t30,
            m_xx_t45, m_xy_t90, m_xz_t90,
            m_yy_t45, m_yz_t90, m_zz_t45);
    }

    collide(drho, ux_t30, uy_t30, uz_t30,
        m_xx_t45, m_xy_t90, m_xz_t90,
        m_yy_t45, m_yz_t90, m_zz_t45,
        force);

    f.mom[idxMom(tx, ty, tz, M_RHO_INDEX, bx, by, bz)] = drho;
    f.mom[idxMom(tx, ty, tz, M_UX_INDEX,  bx, by, bz)] = ux_t30;
    f.mom[idxMom(tx, ty, tz, M_UY_INDEX,  bx, by, bz)] = uy_t30;
    f.mom[idxMom(tx, ty, tz, M_UZ_INDEX,  bx, by, bz)] = uz_t30;
    f.mom[idxMom(tx, ty, tz, M_MXX_INDEX, bx, by, bz)] = m_xx_t45;
    f.mom[idxMom(tx, ty, tz, M_MXY_INDEX, bx, by, bz)] = m_xy_t90;
    f.mom[idxMom(tx, ty, tz, M_MXZ_INDEX, bx, by, bz)] = m_xz_t90;
    f.mom[idxMom(tx, ty, tz, M_MYY_INDEX, bx, by, bz)] = m_yy_t45;
    f.mom[idxMom(tx, ty, tz, M_MYZ_INDEX, bx, by, bz)] = m_yz_t90;
    f.mom[idxMom(tx, ty, tz, M_MZZ_INDEX, bx, by, bz)] = m_zz_t45;

    if (tx == 0 || tx == BLOCK_SIZE_X - 1 ||
        ty == 0 || ty == BLOCK_SIZE_Y - 1 ||
        tz == 0 || tz == BLOCK_SIZE_Z - 1) {
        reconstructPops(pop, drho,
            ux_t30, uy_t30, uz_t30,
            m_xx_t45, m_xy_t90, m_xz_t90,
            m_yy_t45, m_yz_t90, m_zz_t45);

        ghostSave(gWrite, pop, tx, ty, tz, bx, by, bz);
    }

}

#endif
