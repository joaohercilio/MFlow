#ifndef MFLOW_GEOMETRY_HPP
#define MFLOW_GEOMETRY_HPP

#include "core/Domain.hpp"
#include "core/Index.hpp"

#include <cstdint>

/**
 * @brief The prescribed domain face a node lies on, or -1 for none
 *
 * The host counterpart of boundaryNormal/faceOf, reading the case's own table
 * instead of the constant-memory copy. On an edge the lowest axis wins, matching
 * what the kernel does.
 */
inline int faceAt(int x, int y, int z, const uint8_t *faceKind)
{
    const int c[3] = {x, y, z};
    const int n[3] = {NX, NY, NZ};

    for (int k = 0; k < 3; ++k) {
        const int face = c[k] == 0        ? 2 * k
                       : c[k] == n[k] - 1 ? 2 * k + 1
                                          : -1;
        if (face >= 0 && faceKind[face] != NODE_FLUID) return face;
    }
    return -1;
}


/**
 * @brief Marks the blocks that hold nothing but interior fluid
 *
 * A block touches a prescribed face only when it is the first or the last
 * along that face's axis, so the classification needs no look at the nodes.
 */
inline void initGeometry(const uint8_t *faceKind, uint8_t *blockKind)
{
    const int last[3] = {NUM_BLOCK_X - 1, NUM_BLOCK_Y - 1, NUM_BLOCK_Z - 1};

    for (int bz = 0; bz < NUM_BLOCK_Z; ++bz)
        for (int by = 0; by < NUM_BLOCK_Y; ++by)
            for (int bx = 0; bx < NUM_BLOCK_X; ++bx) {
                const int b[3] = {bx, by, bz};

                bool touches = false;
                for (int k = 0; k < 3; ++k) {
                    touches = touches || (b[k] == 0 && faceKind[2 * k] != NODE_FLUID);
                    touches = touches || (b[k] == last[k] && faceKind[2 * k + 1] != NODE_FLUID);
                }

                blockKind[idxBlock(bx, by, bz)] = touches ? BLOCK_MIXED : BLOCK_BULK;
            }
}

#endif //MFLOW_GEOMETRY_HPP
