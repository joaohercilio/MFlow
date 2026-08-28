#ifndef MFLOW_FIELDS_HPP
#define MFLOW_FIELDS_HPP


#include "core/Domain.hpp"
#include "core/HIP.hpp"


static __constant__ dfloat REGION_VELOCITY[3 * 256];
static __constant__ int8_t DOMAIN_NORMAL[6];
static __constant__ uint8_t NODE_KIND[256];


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
 * @brief Uploads the per-region wall velocities to constant memory
 */
inline void setRegionVelocity(const dfloat *v)
{
    HIP_CHECK(hipMemcpyToSymbol(REGION_VELOCITY, v, 3 * 256 * sizeof(dfloat)));
}


/**
 * @brief Uploads the orientation of the six domain faces to constant memory
 *
 * (xMin, xMax, yMin, yMax, zMin, zMax):
 *
 *   -1 / +1 : boundary face
 *      0    : periodic
 *
 * Poiseuille: {0, 0, -1, +1, 0, 0}
 */
inline void setDomainNormal(const int8_t *n)
{
    HIP_CHECK(hipMemcpyToSymbol(DOMAIN_NORMAL, n, 6 * sizeof(int8_t)));
}


/**
 * @brief Uploads what each region id means to constant memory
 *
 * NODE_FLUID     0
 * NODE_SOLID     1
 * NODE_DIRICHLET 2
 * NODE_INFLOW    3
 * NODE_OUTFLOW   4
 */
inline void setNodeKind(const uint8_t *k)
{
    HIP_CHECK(hipMemcpyToSymbol(NODE_KIND, k, 256 * sizeof(uint8_t)));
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
};
#endif //MFLOW_FIELDS_HPP
