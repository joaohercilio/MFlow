#ifndef MRLBM_DOMAIN_HPP_
#define MRLBM_DOMAIN_HPP_

#include "core/Lattice.hpp"

#include <cstdint>
#include <stdexcept>
#include <string>

constexpr int BLOCK_SIZE_X = 8;
constexpr int BLOCK_SIZE_Y = 8;
constexpr int BLOCK_SIZE_Z = sizeof(dfloat) == 8 ? 4 : 8;
constexpr int BLOCK_NODES = BLOCK_SIZE_X * BLOCK_SIZE_Y * BLOCK_SIZE_Z;

constexpr size_t SHARED_POP_COUNT = static_cast<size_t>(Q - 1) * BLOCK_NODES;
static_assert(SHARED_POP_COUNT * sizeof(dfloat) <= 48 * 1024,
              "block population buffer exceeds the shared-memory limit");

constexpr uint8_t REGION_FLUID = 0;
constexpr uint8_t BLOCK_MIXED = 0;
constexpr uint8_t BLOCK_SOLID = 1;
constexpr uint8_t BLOCK_BULK = 2;

constexpr uint8_t NODE_FLUID = 0;
constexpr uint8_t NODE_SOLID = 1;
constexpr uint8_t NODE_DIRICHLET = 2;
constexpr uint8_t NODE_INFLOW = 3;
constexpr uint8_t NODE_OUTFLOW = 4;

static __managed__ int NX {};
static __managed__ int NY {};
static __managed__ int NZ {};

static __managed__ int NUM_BLOCK_X {};
static __managed__ int NUM_BLOCK_Y {};
static __managed__ int NUM_BLOCK_Z {};
static __managed__ int NUM_BLOCKS {};

static __managed__ std::size_t MOM_COUNT {};
static __managed__ std::size_t NODE_COUNT {};

static __managed__ std::size_t GHOST_X_COUNT {};
static __managed__ std::size_t GHOST_Y_COUNT {};
static __managed__ std::size_t GHOST_Z_COUNT {};

static __managed__ dfloat TAU {};
static __managed__ dfloat OMEGA {};


/**
 * @brief Sets the relaxation time and the corresponding collision rate
 *
 * @param tau relaxation time in lattice units, must exceed 0.5
 * @throws std::runtime_error if tau is not greater than 0.5
 */
inline void setRelaxation(dfloat tau)
{
    if (tau <= 0.5)
        throw std::runtime_error("setRelaxation: tau must be greater than 0.5");

    TAU = tau;
    OMEGA = 1.0 / tau;
}


/**
 * @brief Sets the domain extent and derives the block decomposition and buffer sizes
 *
 * @param nx,ny,nz domain extent in nodes, each a multiple of the block size
 * @throws std::runtime_error if an extent is not a multiple of the block size,
 *         or if the block count overflows the 32-bit block-linear index
 */
inline void setDomain(int nx, int ny, int nz)
{
    if (nx % BLOCK_SIZE_X || ny % BLOCK_SIZE_Y || nz % BLOCK_SIZE_Z)
        throw std::runtime_error("setDomain: dimensions must be multiples of the block size (" +
                                 std::to_string(BLOCK_SIZE_X) + ", " +
                                 std::to_string(BLOCK_SIZE_Y) + ", " +
                                 std::to_string(BLOCK_SIZE_Z) + ")");

    NX = nx;
    NY = ny;
    NZ = nz;

    NUM_BLOCK_X = nx / BLOCK_SIZE_X;
    NUM_BLOCK_Y = ny / BLOCK_SIZE_Y;
    NUM_BLOCK_Z = nz / BLOCK_SIZE_Z;

    const size_t blocks = static_cast<size_t>(NUM_BLOCK_X) * NUM_BLOCK_Y * NUM_BLOCK_Z;
    if (blocks > 0x7FFFFFFFu)
        throw std::runtime_error("setDomain: block count overflows the 32-bit block-linear index");

    NUM_BLOCKS = static_cast<int>(blocks);

    NODE_COUNT = static_cast<size_t>(nx) * ny * nz;
    MOM_COUNT = static_cast<size_t>(NUM_MOMENTS) * BLOCK_NODES * NUM_BLOCKS;

    GHOST_X_COUNT = static_cast<size_t>(BLOCK_SIZE_Y) * BLOCK_SIZE_Z * QF * NUM_BLOCKS;
    GHOST_Y_COUNT = static_cast<size_t>(BLOCK_SIZE_X) * BLOCK_SIZE_Z * QF * NUM_BLOCKS;
    GHOST_Z_COUNT = static_cast<size_t>(BLOCK_SIZE_X) * BLOCK_SIZE_Y * QF * NUM_BLOCKS;
}

#endif
