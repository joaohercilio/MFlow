#ifndef MFLOW_FIELDS_HPP
#define MFLOW_FIELDS_HPP


#include "core/Domain.hpp"
#include "core/HIP.hpp"


static __constant__ dfloat FACE_VELOCITY[3 * 6];
static __constant__ uint8_t FACE_KIND[6];


/**
 * @brief The six global face buffers, indexed by idxPopX/Y/Z
 */
struct GhostBuffers
{
    dfloat *X_m = nullptr, *X_p = nullptr;
    dfloat *Y_m = nullptr, *Y_p = nullptr;
    dfloat *Z_m = nullptr, *Z_p = nullptr;
};


/**
 * @brief Uploads the wall velocity of the six domain faces to constant (GPU) memory
 *
 * @param v 3*6 velocity components, pre-scaled by SCALE_U
 */
inline void setFaceVelocity(const dfloat *v)
{
    HIP_CHECK(hipMemcpyToSymbol(FACE_VELOCITY, v, 3 * 6 * sizeof(dfloat)));
}


/**
 * @brief Uploads what each of the six domain faces prescribes
 */
inline void setFaceKind(const uint8_t *k)
{
    HIP_CHECK(hipMemcpyToSymbol(FACE_KIND, k, 6 * sizeof(uint8_t)));
}


/**
 * @brief Works out which prescribed planes a node lies on
 *
 * The outward normal of a face is fixed by which face it is, so only whether
 * the face carries a condition has to be looked up: a periodic face keeps
 * NODE_FLUID. A node away from every prescribed plane comes back with
 * l = {0, 0, 0}.
 *
 * @param l receives the outward normal, one component per axis
 * @param x,y,z absolute node coordinates
 */
__device__ __forceinline__
void boundaryNormal(int *l, int x, int y, int z)
{
    const int c[3] = {x, y, z};
    const int n[3] = {NX, NY, NZ};

    #pragma unroll
    for (int k = 0; k < 3; ++k)
        l[k] = c[k] == 0        ? (FACE_KIND[2 * k]     != NODE_FLUID ? -1 : 0)
             : c[k] == n[k] - 1 ? (FACE_KIND[2 * k + 1] != NODE_FLUID ? +1 : 0)
                                : 0;
}


/**
 * @brief The face a boundary node belongs to
 *
 * On an edge more than one axis is set and the lowest one wins. Nothing
 * downstream can tell the difference: there the prescribed velocity is scaled
 * to zero and the density closure is the wall one whatever the face asked for.
 *
 * @param l outward normal from boundaryNormal, with at least one component set
 */
__host__ __device__ __forceinline__
int faceOf(const int *l)
{
    const int axis = l[0] ? 0 : (l[1] ? 1 : 2);
    return 2 * axis + (l[axis] > 0);
}


/**
 * @brief Uniform body force, pre-scaled by SCALE_U
 */
struct Force
{
    dfloat x_t30 = 0.0;
    dfloat y_t30 = 0.0;
    dfloat z_t30 = 0.0;
};


/**
 * @brief Device-side state of the domain
 */
struct Fields
{
    dfloat  *mom       = nullptr;
    uint8_t *regionId  = nullptr;
    uint8_t *bulk      = nullptr;
    uint8_t *blockKind = nullptr;
    /** Three components per node, null when the body force is uniform */
    dfloat  *forceField = nullptr;
};
#endif //MFLOW_FIELDS_HPP
