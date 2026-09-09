#ifndef MFLOW_INDEX_HPP
#define MFLOW_INDEX_HPP

#include "core/Domain.hpp"


/**
 * @brief Calculates the index to a per-block value
 *
 * @param bx,by,bz block number in x, y, z direction (0 .. NUM_BLOCK_{X,Y,Z}-1)
 * @returns The offset into a per-block array
 */
__host__ __device__ __forceinline__
size_t idxBlock(int bx, int by, int bz)
{
    return static_cast<size_t>(bx) + NUM_BLOCK_X * (by + NUM_BLOCK_Y * bz);
}


/**
 * @brief Calculates the index to a per-node scalar in global memory
 *
 * @param tx,ty,tz thread number in x, y, z direction (0 .. BLOCK_SIZE_{X,Y,Z}-1)
 * @param bx,by,bz block number in x, y, z direction (0 .. NUM_BLOCK_{X,Y,Z}-1)
 * @returns The offset into a per-node scalar array
 */
__host__ __device__ __forceinline__
size_t idxScalarBlock(int tx, int ty, int tz, int bx, int by, int bz)
{
    const int offsetInBlock = tx + BLOCK_SIZE_X * (ty + BLOCK_SIZE_Y * tz);
    return idxBlock(bx, by, bz) * BLOCK_NODES + offsetInBlock;
}


/**
 * @brief Calculates the index to a specific moment in global memory
 *
 * The expression is the nested (Horner) form of the SoAoS
 *
 * @param tx,ty,tz thread number in x, y, z direction (0 .. BLOCK_SIZE_{X,Y,Z}-1)
 * @param momIdx index of the desired moment (0 .. NUM_MOMENTS-1)
 * @param bx,by,bz block number in x, y, z direction (0 .. NUM_BLOCK_{X,Y,Z}-1)
 * @returns The offset into the moments array
 */
__host__ __device__ __forceinline__
size_t idxMom(int tx, int ty, int tz, int momIdx, int bx, int by, int bz)
{
    const int offsetInBlock = tx + BLOCK_SIZE_X * (ty + BLOCK_SIZE_Y * (tz + BLOCK_SIZE_Z * momIdx));
    return idxBlock(bx, by, bz) * (BLOCK_NODES * NUM_MOMENTS) + offsetInBlock;
}


/**
 * @brief Calculates the index to one component of the body force field
 *
 * Same SoAoS layout as the moments, with three components per node.
 *
 * @param tx,ty,tz thread number in x, y, z direction
 * @param comp component of the force (0 = x, 1 = y, 2 = z)
 * @param bx,by,bz block number in x, y, z direction
 * @returns The offset into the force field array
 */
__host__ __device__ __forceinline__
size_t idxForce(int tx, int ty, int tz, int comp, int bx, int by, int bz)
{
    const int offsetInBlock = tx + BLOCK_SIZE_X * (ty + BLOCK_SIZE_Y * (tz + BLOCK_SIZE_Z * comp));
    return idxBlock(bx, by, bz) * (BLOCK_NODES * 3) + offsetInBlock;
}


/**
 * @brief Calculates the index to a specific moment in global memory
 *        from absolute domain coordinates
 *
 * The quotient of a coordinate by the block size is the block number, the
 * remainder the thread number within it.
 *
 * @param x,y,z absolute node coordinates (0 .. N{X,Y,Z}-1)
 * @param momIdx index of the desired moment (0 .. NUM_MOMENTS-1)
 * @returns The offset into the moments array
 */
__host__ __device__ __forceinline__
size_t idxMomGlobal(int x, int y, int z, int momIdx)
{
    return idxMom(x % BLOCK_SIZE_X, y % BLOCK_SIZE_Y, z % BLOCK_SIZE_Z, momIdx,
                  x / BLOCK_SIZE_X, y / BLOCK_SIZE_Y, z / BLOCK_SIZE_Z);
}


/**
 * @brief Calculates the index to a population inside the block-local buffer
 *
 * @param tx,ty,tz thread number in x, y, z direction (0 .. BLOCK_SIZE_{X,Y,Z}-1)
 * @param slot buffer slot (0 .. Q-2)
 * @returns The offset into the block population buffer
 */
__host__ __device__ __forceinline__
size_t idxPopBlock(int tx, int ty, int tz, int slot)
{
    return tx + BLOCK_SIZE_X * (ty + BLOCK_SIZE_Y * (tz + BLOCK_SIZE_Z * slot));
}


/**
 * @brief Index into the x-face buffer (y-z plane, normal along x)
 *
 * @param ty,tz thread number in y, z direction (0 .. BLOCK_SIZE_{Y,Z}-1)
 * @param slot face buffer slot (0 .. QF-1)
 * @param bx,by,bz block number in x, y, z direction
 * @returns The offset into X_m or X_p
 */
__device__ __forceinline__
size_t idxPopX(int ty, int tz, int slot, int bx, int by, int bz)
{
    const int offsetInFace = ty + BLOCK_SIZE_Y * (tz + BLOCK_SIZE_Z * slot);
    return idxBlock(bx, by, bz) * (BLOCK_SIZE_Y * BLOCK_SIZE_Z * QF) + offsetInFace;
}


/**
 * @brief Index into the y-face buffer (x-z plane, normal along y)
 *
 * @param tx,tz thread number in x, z direction (0 .. BLOCK_SIZE_{X,Z}-1)
 * @param slot face buffer slot (0 .. QF-1)
 * @param bx,by,bz block number in x, y, z direction
 * @returns The offset into Y_m or Y_p
 */
__device__ __forceinline__
size_t idxPopY(int tx, int tz, int slot, int bx, int by, int bz)
{
    const int offsetInFace = tx + BLOCK_SIZE_X * (tz + BLOCK_SIZE_Z * slot);
    return idxBlock(bx, by, bz) * (BLOCK_SIZE_X * BLOCK_SIZE_Z * QF) + offsetInFace;
}


/**
 * @brief Index into the z-face buffer (x-y plane, normal along z)
 *
 * @param tx,ty thread number in x, y direction (0 .. BLOCK_SIZE_{X,Y}-1)
 * @param slot face buffer slot (0 .. QF-1)
 * @param bx,by,bz block number in x, y, z direction
 * @returns The offset into Z_m or Z_p
 */
__device__ __forceinline__
size_t idxPopZ(int tx, int ty, int slot, int bx, int by, int bz)
{
    const int offsetInFace = tx + BLOCK_SIZE_X * (ty + BLOCK_SIZE_Y * slot);
    return idxBlock(bx, by, bz) * (BLOCK_SIZE_X * BLOCK_SIZE_Y * QF) + offsetInFace;
}


/**
 * @brief Calculates the index to a per-node scalar from absolute domain coordinates
 *
 * @param x,y,z absolute node coordinates (0 .. N{X,Y,Z}-1)
 * @returns The offset into a per-node scalar array
 */
__host__ __device__ __forceinline__
size_t idxScalarGlobal(int x, int y, int z)
{
    return idxScalarBlock(x % BLOCK_SIZE_X, y % BLOCK_SIZE_Y, z % BLOCK_SIZE_Z,
                          x / BLOCK_SIZE_X, y / BLOCK_SIZE_Y, z / BLOCK_SIZE_Z);
}

#endif //MFLOW_INDEX_HPP
