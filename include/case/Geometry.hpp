#ifndef MFLOW_GEOMETRY_HPP
#define MFLOW_GEOMETRY_HPP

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
 * @brief What a node is, once the voxel geometry and the domain faces are both
 *        taken into account
 *
 * Every non-zero region is a solid voxel, and it wins over the face it sits on.
 * A node on a prescribed plane takes that face's kind; anything else is fluid.
 */
inline uint8_t kindAt(int x, int y, int z, const uint8_t *regionId, const uint8_t *faceKind)
{
    if (regionId[idxScalarGlobal(x, y, z)] != REGION_FLUID) return NODE_SOLID;

    const int face = faceAt(x, y, z, faceKind);
    return face < 0 ? NODE_FLUID : faceKind[face];
}


/**
 * @brief Classifies the geometry, per node and per block
 */
inline void initGeometry(const uint8_t *regionId, const uint8_t *faceKind, uint8_t *bulk, uint8_t *blockKind)
{
    for (int bz = 0; bz < NUM_BLOCK_Z; ++bz) {
        for (int by = 0; by < NUM_BLOCK_Y; ++by) {
            for (int bx = 0; bx < NUM_BLOCK_X; ++bx) {
                bool solid = true;
                bool all = true;

                for (int tz = 0; tz < BLOCK_SIZE_Z; ++tz)
                    for (int ty = 0; ty < BLOCK_SIZE_Y; ++ty)
                        for (int tx = 0; tx < BLOCK_SIZE_X; ++tx) {
                            const int x = bx * BLOCK_SIZE_X + tx;
                            const int y = by * BLOCK_SIZE_Y + ty;
                            const int z = bz * BLOCK_SIZE_Z + tz;

                            const size_t node = idxScalarBlock(tx, ty, tz, bx, by, bz);

                            const uint8_t self = kindAt(x, y, z, regionId, faceKind);

                            bool isBulk = self == NODE_FLUID;

                            for (int i = 1; i < Q && isBulk; ++i) {
                                const int sx = (x - lattice_speed(i, 0) + NX) % NX;
                                const int sy = (y - lattice_speed(i, 1) + NY) % NY;
                                const int sz = (z - lattice_speed(i, 2) + NZ) % NZ;

                                isBulk = regionId[idxScalarGlobal(sx, sy, sz)] == REGION_FLUID;
                            }

                            bulk[node] = isBulk ? 1 : 0;

                            solid = solid && self == NODE_SOLID;
                            all = all && isBulk;
                        }

                blockKind[idxBlock(bx, by, bz)] = solid ? BLOCK_SOLID : (all ? BLOCK_BULK : BLOCK_MIXED);
            }
        }
    }
}

#endif //MFLOW_GEOMETRY_HPP
