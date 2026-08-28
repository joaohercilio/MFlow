#ifndef MFLOW_GEOMETRY_HPP
#define MFLOW_GEOMETRY_HPP

#include "core/Index.hpp"
#include <cstdint>

/**
 * @brief Classifies the geometry, per node and per block
 */
inline void initGeometry(const uint8_t *regionId, const uint8_t *nodeKind,
                  uint8_t *bulk, uint8_t *blockKind)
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
                            const uint8_t self = nodeKind[regionId[node]];

                            bool isBulk = self == NODE_FLUID;

                            for (int i = 1; i < Q && isBulk; ++i) {
                                const int sx = (x - lattice_speed(i, 0) + NX) % NX;
                                const int sy = (y - lattice_speed(i, 1) + NY) % NY;
                                const int sz = (z - lattice_speed(i, 2) + NZ) % NZ;

                                isBulk = nodeKind[regionId[idxScalarGlobal(sx, sy, sz)]] != NODE_SOLID;
                            }

                            bulk[node] = isBulk ? 1 : 0;

                            solid = solid && self == NODE_SOLID;
                            all = all && isBulk;
                        }

                blockKind[idxBlock(bx, by, bz)] =
                    solid ? BLOCK_SOLID : (all ? BLOCK_BULK : BLOCK_MIXED);
            }
        }
    }
}

#endif //MFLOW_GEOMETRY_HPP
