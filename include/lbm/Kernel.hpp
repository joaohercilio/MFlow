#ifndef MFLOW_KERNEL_HPP
#define MFLOW_KERNEL_HPP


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
 * @brief Initialises the moments to rest at the reference density
 */
__global__ __launch_bounds__(BLOCK_NODES)
void initMoments(Fields f)
{
    const int tx = threadIdx.x, ty = threadIdx.y, tz = threadIdx.z;
    const int bx = blockIdx.x, by = blockIdx.y, bz = blockIdx.z;

    writeEquilibriumMoments(f, tx, ty, tz, bx, by, bz, 0.0, 0.0, 0.0, 0.0);
}


/**
 * @brief Fills the face buffers for the first step
 */
__global__ __launch_bounds__(BLOCK_NODES)
void initGhost(Fields f, GhostBuffers ghost)
{
    const int tx = threadIdx.x, ty = threadIdx.y, tz = threadIdx.z;
    const int bx = blockIdx.x, by = blockIdx.y, bz = blockIdx.z;

    dfloat m[NUM_MOMENTS], pop[Q];
    loadMoments(f, tx, ty, tz, bx, by, bz, m);
    reconstructPops(pop, m);

    ghostSave(ghost, pop, tx, ty, tz, bx, by, bz);
}


/**
 * @brief Uploads a body force field in slabs of block layers
 *
 * @param bzOffset index of the first block layer held by @p field
 */
__global__ __launch_bounds__(BLOCK_NODES)
void initForce(Fields f, const float *field, int bzOffset)
{
    const int tx = threadIdx.x, ty = threadIdx.y, tz = threadIdx.z;
    const int bx = blockIdx.x, by = blockIdx.y, bz = blockIdx.z + bzOffset;

    const int x = bx * BLOCK_SIZE_X + tx;
    const int y = by * BLOCK_SIZE_Y + ty;
    const int z = blockIdx.z * BLOCK_SIZE_Z + tz;

    const size_t node = 3 * ((static_cast<size_t>(z) * NY + y) * NX + x);

    #pragma unroll
    for (int c = 0; c < 3; ++c)
        f.forceField[idxForce(tx, ty, tz, c, bx, by, bz)] = SCALE_U * field[node + c];
}


/**
 * @brief One LBM time step for one block
 */
template <bool FORCE_FIELD>
__global__ __launch_bounds__(BLOCK_NODES, 2)
void lbmStep(Fields f, GhostBuffers gRead, GhostBuffers gWrite, Force force)
{
    const int tx = threadIdx.x, ty = threadIdx.y, tz = threadIdx.z;
    const int bx = blockIdx.x, by = blockIdx.y, bz = blockIdx.z;

    __shared__ dfloat s_pop[SHARED_POP_COUNT];

    // a bulk block holds only interior fluid, so the domain faces have nothing
    // to say about its nodes; elsewhere a node on a prescribed face is a
    // boundary node, with l its outward normal
    int l[3] = {0, 0, 0};
    if (f.blockKind[idxBlock(bx, by, bz)] != BLOCK_BULK)
        boundaryNormal(l, bx * BLOCK_SIZE_X + tx, by * BLOCK_SIZE_Y + ty, bz * BLOCK_SIZE_Z + tz);

    const bool boundary = l[0] || l[1] || l[2];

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

    dfloat pop[Q];
    reconstructPops(pop, drho, ux_t30, uy_t30, uz_t30,
                    m_xx_t45, m_xy_t90, m_xz_t90, m_yy_t45, m_yz_t90, m_zz_t45);

    #pragma unroll
    for (int i = 1; i < Q; ++i)
        s_pop[idxPopBlock(tx, ty, tz, i - 1)] = pop[i];

    __syncthreads();

    streaming(pop, s_pop, tx, ty, tz);
    ghostLoad(gRead, pop, tx, ty, tz, bx, by, bz);

    if (boundary)
        applyDirichlet(pop, l, faceOf(l), drho,
            ux_t30, uy_t30, uz_t30,
            m_xx_t45, m_xy_t90, m_xz_t90,
            m_yy_t45, m_yz_t90, m_zz_t45);
    else
        computeMoments(pop, drho,
            ux_t30, uy_t30, uz_t30,
            m_xx_t45, m_xy_t90, m_xz_t90,
            m_yy_t45, m_yz_t90, m_zz_t45);

    if constexpr (FORCE_FIELD) {
        force.x_t30 = f.forceField[idxForce(tx, ty, tz, 0, bx, by, bz)];
        force.y_t30 = f.forceField[idxForce(tx, ty, tz, 1, bx, by, bz)];
        force.z_t30 = f.forceField[idxForce(tx, ty, tz, 2, bx, by, bz)];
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
