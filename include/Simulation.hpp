#ifndef MRLBM_SIMULATION_HPP_
#define MRLBM_SIMULATION_HPP_

#include "include/case/Geometry.hpp"
#include "include/functions/Conservation.hpp"
#include "include/functions/Forces.hpp"
#include "include/functions/Turbulence.hpp"

#include "core/HIP.hpp"
#include "lbm/Kernel.hpp"
#include "output/Probes.hpp"

#include <algorithm>
#include <vector>
#include <utility>

/** Upper bound on the staging buffer that carries an initial field to the device */
constexpr size_t INIT_STAGING_FLOATS = 32 * 1024 * 1024 / sizeof(float);

static_assert(CONSERVATION_SUMS <= MAX_REDUCTION_SLOTS &&
              TURBULENCE_SLOTS <= MAX_REDUCTION_SLOTS &&
              FORCES_SUMS <= MAX_REDUCTION_SLOTS,
              "a reduction kernel writes more values per block than the shared "
              "partial buffer holds: raise MAX_REDUCTION_SLOTS");

struct Simulation
{
    Fields f;
    GhostBuffers gA, gB;
    double *partial = nullptr;
    bool openBoundary = false;

    int *probeCoords = nullptr;
    dfloat *probeValues = nullptr;
    int probeCount = 0;

    dim3 grid()    const { return dim3(NUM_BLOCK_X, NUM_BLOCK_Y, NUM_BLOCK_Z); }

    dim3 threads() const { return dim3(BLOCK_SIZE_X, BLOCK_SIZE_Y, BLOCK_SIZE_Z); }

    static void allocGhost(GhostBuffers &g)
    {
        HIP_CHECK(hipMalloc(&g.X_m, GHOST_X_COUNT * sizeof(dfloat)));
        HIP_CHECK(hipMalloc(&g.X_p, GHOST_X_COUNT * sizeof(dfloat)));
        HIP_CHECK(hipMalloc(&g.Y_m, GHOST_Y_COUNT * sizeof(dfloat)));
        HIP_CHECK(hipMalloc(&g.Y_p, GHOST_Y_COUNT * sizeof(dfloat)));
        HIP_CHECK(hipMalloc(&g.Z_m, GHOST_Z_COUNT * sizeof(dfloat)));
        HIP_CHECK(hipMalloc(&g.Z_p, GHOST_Z_COUNT * sizeof(dfloat)));
    }

    void allocate()
    {
        const size_t nodes = NODE_COUNT;

        HIP_CHECK(hipMalloc(&f.mom, MOM_COUNT * sizeof(dfloat)));
        HIP_CHECK(hipMalloc(&f.regionId, nodes * sizeof(uint8_t)));
        HIP_CHECK(hipMalloc(&f.bulk, nodes * sizeof(uint8_t)));
        HIP_CHECK(hipMalloc(&f.blockKind, NUM_BLOCKS * sizeof(uint8_t)));
        HIP_CHECK(hipMalloc(&partial, static_cast<size_t>(NUM_BLOCKS) *
                                      MAX_REDUCTION_SLOTS * sizeof(double)));

        allocGhost(gA);
        allocGhost(gB);
    }

    void setGeometry(const std::vector<uint8_t> &regionId)
    {
        std::vector<uint8_t> kind(256, NODE_SOLID);
        kind[REGION_FLUID] = NODE_FLUID;

        const int8_t noNormal[6] = {0, 0, 0, 0, 0, 0};
        setGeometry(regionId, std::vector<dfloat>(3 * 256, 0.0), noNormal, kind);
    }


    void setGeometry(const std::vector<uint8_t> &regionId,
                     const std::vector<dfloat> &regionVelocity,
                     const int8_t *domainNormal,
                     const std::vector<uint8_t> &nodeKind)
    {
        const size_t nodes = NODE_COUNT;

        std::vector<uint8_t> bulk(nodes);
        std::vector<uint8_t> blockKind(NUM_BLOCKS);

        openBoundary = false;
        for (uint8_t k : nodeKind)
            openBoundary = openBoundary || k == NODE_INFLOW || k == NODE_OUTFLOW;

        setRegionVelocity(regionVelocity.data());
        setDomainNormal(domainNormal);
        setNodeKind(nodeKind.data());

        initGeometry(regionId.data(), nodeKind.data(), bulk.data(), blockKind.data());

        HIP_CHECK(hipMemcpy(f.regionId, regionId.data(), nodes, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(f.bulk, bulk.data(), nodes, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(f.blockKind, blockKind.data(), NUM_BLOCKS, hipMemcpyHostToDevice));
    }


    void setProbes(const std::vector<Probe> &probes)
    {
        probeCount = static_cast<int>(probes.size());
        if (probeCount == 0) return;

        std::vector<int> coords(3 * probes.size());
        for (size_t i = 0; i < probes.size(); ++i) {
            coords[3 * i + 0] = probes[i].x;
            coords[3 * i + 1] = probes[i].y;
            coords[3 * i + 2] = probes[i].z;
        }

        HIP_CHECK(hipMalloc(&probeCoords, coords.size() * sizeof(int)));
        HIP_CHECK(hipMemcpy(probeCoords, coords.data(), coords.size() * sizeof(int),
                            hipMemcpyHostToDevice));
        HIP_CHECK(hipMalloc(&probeValues, PROBE_VALUES * probes.size() * sizeof(dfloat)));
    }

    std::vector<dfloat> probes() const
    {
        std::vector<dfloat> host(PROBE_VALUES * probeCount);
        if (probeCount == 0) return host;

        constexpr int threadsPerBlock = 64;
        const int blocks = (probeCount + threadsPerBlock - 1) / threadsPerBlock;

        sampleProbes<<<blocks, threadsPerBlock>>>(f.mom, probeCoords, probeValues, probeCount);
        HIP_CHECK(hipGetLastError());
        HIP_CHECK(hipDeviceSynchronize());

        HIP_CHECK(hipMemcpy(host.data(), probeValues, host.size() * sizeof(dfloat),
                            hipMemcpyDeviceToHost));
        return host;
    }


    void restore(const std::vector<dfloat> &mom)
    {
        HIP_CHECK(hipMemcpy(f.mom, mom.data(), MOM_COUNT * sizeof(dfloat),
                            hipMemcpyHostToDevice));
        finishInit();
    }


    /**
     * @brief Uploads an initial field in slabs of block layers
     *
     * Staging the whole field at once holds a second copy of the domain on the
     * device while the moments are already resident, so the largest case that
     * fits would be set by the startup peak rather than by the solver. The
     * field is laid out with z slowest, so a run of block layers is contiguous
     * and can be uploaded through a staging buffer of bounded size.
     */
    void initialize(const std::vector<float> &field)
    {
        const int stride = static_cast<int>(field.size() / NODE_COUNT);

        const size_t layer = static_cast<size_t>(stride) * BLOCK_SIZE_Z * NY * NX;
        const int layers = std::clamp(static_cast<int>(INIT_STAGING_FLOATS / layer),
                                      1, NUM_BLOCK_Z);

        float *d = nullptr;
        HIP_CHECK(hipMalloc(&d, layers * layer * sizeof(float)));

        for (int bz = 0; bz < NUM_BLOCK_Z; bz += layers) {
            const int n = std::min(layers, NUM_BLOCK_Z - bz);

            HIP_CHECK(hipMemcpy(d, field.data() + static_cast<size_t>(bz) * layer,
                                n * layer * sizeof(float), hipMemcpyHostToDevice));

            initField<<<dim3(NUM_BLOCK_X, NUM_BLOCK_Y, n), threads()>>>(f, d, stride, bz);
            HIP_CHECK(hipGetLastError());
            HIP_CHECK(hipDeviceSynchronize());
        }
        HIP_CHECK(hipFree(d));

        finishInit();
    }


    void initialize(dfloat ux, dfloat uy, dfloat uz)
    {
        initMoments<<<grid(), threads()>>>(f, ux, uy, uz);
        HIP_CHECK(hipGetLastError());

        finishInit();
    }


    void finishInit()
    {
        initGhost<<<grid(), threads()>>>(f, gA);
        HIP_CHECK(hipGetLastError());
        HIP_CHECK(hipDeviceSynchronize());
    }


    void run(int steps, Force force)
    {
        for (int t = 0; t < steps; ++t) {
            if (openBoundary) lbmStep<true><<<grid(), threads()>>>(f, gA, gB, force);
            else              lbmStep<false><<<grid(), threads()>>>(f, gA, gB, force);
            std::swap(gA, gB);
        }
        HIP_CHECK(hipGetLastError());
        HIP_CHECK(hipDeviceSynchronize());
    }


    Conservation conservation() const
    {
        reduceConservation<<<grid(), threads()>>>(f, partial);
        return gatherConservation(collect(CONSERVATION_SUMS));
    }


    Turbulence turbulence() const
    {
        reduceTurbulence<<<grid(), threads()>>>(f, partial);
        return gatherTurbulence(collect(TURBULENCE_SLOTS));
    }


    RegionForce forces(int region) const
    {
        reduceForces<<<grid(), threads()>>>(f, partial, region);
        return gatherForces(collect(FORCES_SUMS));
    }


    std::vector<dfloat> moments() const
    {
        std::vector<dfloat> out(MOM_COUNT);
        HIP_CHECK(hipMemcpy(out.data(), f.mom, MOM_COUNT * sizeof(dfloat), hipMemcpyDeviceToHost));
        return out;
    }


    std::vector<double> collect(int stride) const
    {
        HIP_CHECK(hipGetLastError());
        HIP_CHECK(hipDeviceSynchronize());

        const size_t count = static_cast<size_t>(NUM_BLOCKS) * stride;
        std::vector<double> host(count);
        HIP_CHECK(hipMemcpy(host.data(), partial, count * sizeof(double), hipMemcpyDeviceToHost));
        return host;
    }


    void release()
    {
        HIP_CHECK(hipFree(f.mom));
        HIP_CHECK(hipFree(f.regionId));
        HIP_CHECK(hipFree(f.bulk));
        HIP_CHECK(hipFree(f.blockKind));
        HIP_CHECK(hipFree(partial));
        if (probeCoords) HIP_CHECK(hipFree(probeCoords));
        if (probeValues) HIP_CHECK(hipFree(probeValues));

        for (GhostBuffers *g : {&gA, &gB}) {
            HIP_CHECK(hipFree(g->X_m)); HIP_CHECK(hipFree(g->X_p));
            HIP_CHECK(hipFree(g->Y_m)); HIP_CHECK(hipFree(g->Y_p));
            HIP_CHECK(hipFree(g->Z_m)); HIP_CHECK(hipFree(g->Z_p));
        }
    }
};

#endif
