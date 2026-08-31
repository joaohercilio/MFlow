#ifndef MFLOW_LATTICE_HPP
#define MFLOW_LATTICE_HPP

#include "core/HIP.hpp"
#include "core/Precision.hpp"

/** Number of populations */
constexpr int Q  = 19;
/** Number of populations that cross a face */
constexpr int QF = 5;

constexpr dfloat W0 = 1.0 / 3.0;
constexpr dfloat W1 = 1.0 / 18.0;
constexpr dfloat W2 = 1.0 / 36.0;

constexpr dfloat as2 = 3.0;
constexpr dfloat cs2 = 1.0 / 3.0;

constexpr int M_RHO_INDEX = 0;
constexpr int M_UX_INDEX  = 1;
constexpr int M_UY_INDEX  = 2;
constexpr int M_UZ_INDEX  = 3;
constexpr int M_MXX_INDEX = 4;
constexpr int M_MXY_INDEX = 5;
constexpr int M_MXZ_INDEX = 6;
constexpr int M_MYZ_INDEX = 8;
constexpr int M_MYY_INDEX = 7;
constexpr int M_MZZ_INDEX = 9;
constexpr int NUM_MOMENTS = 10;

constexpr dfloat RHO_0     = 1.0;

constexpr dfloat SCALE_U   = as2;
constexpr dfloat SCALE_MAA = as2 * as2 / 2.0;
constexpr dfloat SCALE_MAB = as2 * as2;


/**
 * @brief One component of a D3Q19 lattice velocity
 *
 *     i:   0  1  2  3  4  5  6  7  8  9 10 11 12 13 14 15 16 17 18
 *    cx:   0  1 -1  0  0  0  0  1 -1  1 -1  0  0  1 -1  1 -1  0  0
 *    cy:   0  0  0  1 -1  0  0  1 -1  0  0  1 -1 -1  1  0  0  1 -1
 *    cz:   0  0  0  0  0  1 -1  0  0  1 -1  1 -1  0  0 -1  1 -1  1
 *
 * Opposite directions are adjacent, so the reflection of i is i+1 for odd i
 * and i-1 for even i.
 *
 * @param i population index (0 .. Q-1)
 * @param d component (0 = x, 1 = y, 2 = z)
 * @returns The velocity component
 */
__host__ __device__ __forceinline__
int lattice_speed(int i, int d)
{
    constexpr int C[Q][3] = {
        { 0,  0,  0},
        { 1,  0,  0}, {-1,  0,  0}, { 0,  1,  0}, { 0, -1,  0}, { 0,  0,  1}, { 0,  0, -1},
        { 1,  1,  0}, {-1, -1,  0}, { 1,  0,  1}, {-1,  0, -1}, { 0,  1,  1}, { 0, -1, -1},
        { 1, -1,  0}, {-1,  1,  0}, { 1,  0, -1}, {-1,  0,  1}, { 0,  1, -1}, { 0, -1,  1}
    };

    return C[i][d];
}


/**
 * @brief The lattice weight of one population
 *
 * @param i population index (0 .. Q-1)
 * @returns Its weight
 */
__host__ __device__ __forceinline__
dfloat weight(int i)
{
    constexpr dfloat W[Q] = {
        W0,
        W1, W1, W1, W1, W1, W1,
        W2, W2, W2, W2, W2, W2, W2, W2, W2, W2, W2, W2
    };

    return W[i];
}


/**
 * @brief The population index stored in a given face buffer slot
 *
 * @param axis face normal (0 = x, 1 = y, 2 = z)
 * @param sign face side, negative selects the _m buffer, positive the _p one
 * @param slot slot within the face buffer (0 .. QF-1)
 * @returns The population index (1 .. Q-1)
 */
__host__ __device__ __forceinline__
int facePop(int axis, int sign, int slot)
{
    constexpr int T[3][2][QF] = {
        {{ 2,  8, 10, 14, 16}, { 1,  7,  9, 13, 15}},
        {{ 4,  8, 12, 13, 18}, { 3,  7, 11, 14, 17}},
        {{ 6, 10, 12, 15, 17}, { 5,  9, 11, 16, 18}}
    };

    return T[axis][sign > 0 ? 1 : 0][slot];
}

#endif //MFLOW_LATTICE_HPP
