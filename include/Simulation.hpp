#ifndef MFLOW_SIMULATION_HPP
#define MFLOW_SIMULATION_HPP

#include "case/Geometry.hpp"
#include "core/HIP.hpp"
#include "functions/Conservation.hpp"
#include "functions/Spectrum.hpp"
#include "functions/Turbulence.hpp"
#include "lbm/Kernel.hpp"
#include "output/Probes.hpp"

#include <algorithm>
#include <vector>
#include <utility>

/** Upper bound on the staging buffer that carries an initial field to the device */
constexpr size_t INIT_STAGING_FLOATS = 32 * 1024 * 1024 / sizeof(float);

static_assert(CONSERVATION_SUMS <= MAX_REDUCTION_SLOTS &&
              TURBULENCE_SUMS <= MAX_REDUCTION_SLOTS,
              "a reduction kernel writes more values per block than the shared "
              "partial buffer holds: raise MAX_REDUCTION_SLOTS");

struct Simulation
{
    Fields f;
    GhostBuffers gA, gB;
    double *partial = nullptr;
    Spectrum spectrum_;

    int *probeCoords = nullptr;
    dfloat *probeValues = nullptr;
    int probeCount = 0;

    dim3 grid()    const { return dim3(NUM_BLOCK_X, NUM_BLOCK_Y, NUM_BLOCK_Z); }

    dim3 threads() const { return dim3(BLOCK_SIZE_X, BLOCK_SIZE_Y, BLOCK_SIZE_Z); }

    /**
    * @brief Allocates two ghost buffers on GPU memory
    */
    static void allocGhost(GhostBuffers &g)
    {
        HIP_CHECK(hipMalloc(&g.X_m, GHOST_X_COUNT * sizeof(dfloat)));
        HIP_CHECK(hipMalloc(&g.X_p, GHOST_X_COUNT * sizeof(dfloat)));
        HIP_CHECK(hipMalloc(&g.Y_m, GHOST_Y_COUNT * sizeof(dfloat)));
        HIP_CHECK(hipMalloc(&g.Y_p, GHOST_Y_COUNT * sizeof(dfloat)));
        HIP_CHECK(hipMalloc(&g.Z_m, GHOST_Z_COUNT * sizeof(dfloat)));
        HIP_CHECK(hipMalloc(&g.Z_p, GHOST_Z_COUNT * sizeof(dfloat)));
    }

    /**
     * @brief Allocates all fields on GPU memory
     */
    void allocate()
    {
        // 10 moments at each node
        HIP_CHECK(hipMalloc(&f.mom, MOM_COUNT * sizeof(dfloat)));

        // 1 uint that identify if the block is bulk
        HIP_CHECK(hipMalloc(&f.blockKind, NUM_BLOCKS * sizeof(uint8_t)));

        // the intermediate reduction buffer
        HIP_CHECK(hipMalloc(&partial, static_cast<size_t>(NUM_BLOCKS) * MAX_REDUCTION_SLOTS * sizeof(double)));

        //the ghost buffers
        allocGhost(gA);
        allocGhost(gB);
    }

    void setGeometry(const std::vector<dfloat> &faceVelocity, const uint8_t *faceKind)
    {
        // sets the velocity and the kind (dirichlet, or fluid for a periodic
        // face) of each face and sends them to GPU memory
        setFaceVelocity(faceVelocity.data());
        setFaceKind(faceKind);

        // classifies which blocks are bulk/mixed and sends it to GPU memory
        std::vector<uint8_t> blockKind(NUM_BLOCKS);
        initGeometry(faceKind, blockKind.data());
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
        HIP_CHECK(hipMemcpy(probeCoords, coords.data(), coords.size() * sizeof(int), hipMemcpyHostToDevice));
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
     * @brief Initialises the moments from a host field of 4 or 10 values per node
     */
    void initialize(const std::vector<float> &field)
    {
        const int stride = static_cast<int>(field.size() / NODE_COUNT);

        uploadSlabs(field, stride, [&](const float *d, int n, int bz) {
            initField<<<dim3(NUM_BLOCK_X, NUM_BLOCK_Y, n), threads()>>>(f, d, stride, bz);
        });

        finishInit();
    }


    /**
     * @brief Starts from rest at the reference density
     */
    void initialize()
    {
        initMoments<<<grid(), threads()>>>(f);
        HIP_CHECK(hipGetLastError());

        finishInit();
    }


    void finishInit()
    {
        initGhost<<<grid(), threads()>>>(f, gA);
        HIP_CHECK(hipGetLastError());
        HIP_CHECK(hipDeviceSynchronize());
    }


    /**
     * @brief Uploads a body force field, which then replaces the uniform force
     */
    void setForceField(const std::vector<float> &field)
    {
        HIP_CHECK(hipMalloc(&f.forceField, 3 * NODE_COUNT * sizeof(dfloat)));

        uploadSlabs(field, 3, [&](const float *d, int n, int bz) {
            initForce<<<dim3(NUM_BLOCK_X, NUM_BLOCK_Y, n), threads()>>>(f, d, bz);
        });
    }


    /**
     * @brief Streams a z-major host field through a bounded device buffer,
     *        one group of block layers at a time
     *
     * @param stride values per node
     * @param launch runs the kernel on n block layers from layer bz, reading
     *               the staged values from d
     */
    template <class Launch>
    void uploadSlabs(const std::vector<float> &field, int stride, Launch launch)
    {
        const size_t layer = static_cast<size_t>(stride) * BLOCK_SIZE_Z * NY * NX;
        const int layers = std::clamp(static_cast<int>(INIT_STAGING_FLOATS / layer),
                                      1, NUM_BLOCK_Z);

        float *d = nullptr;
        HIP_CHECK(hipMalloc(&d, layers * layer * sizeof(float)));

        for (int bz = 0; bz < NUM_BLOCK_Z; bz += layers) {
            const int n = std::min(layers, NUM_BLOCK_Z - bz);

            HIP_CHECK(hipMemcpy(d, field.data() + static_cast<size_t>(bz) * layer,
                                n * layer * sizeof(float), hipMemcpyHostToDevice));

            launch(d, n, bz);
            HIP_CHECK(hipGetLastError());
            HIP_CHECK(hipDeviceSynchronize());
        }
        HIP_CHECK(hipFree(d));
    }


    void run(int steps, Force force)
    {
        const bool field = f.forceField != nullptr;

        for (int t = 0; t < steps; ++t) {
            if (field) lbmStep<true ><<<grid(), threads()>>>(f, gA, gB, force);
            else       lbmStep<false><<<grid(), threads()>>>(f, gA, gB, force);
            std::swap(gA, gB);
        }
        HIP_CHECK(hipGetLastError());
        HIP_CHECK(hipDeviceSynchronize());
    }


    void enableSpectrum() { spectrum_.allocate(); }

    int spectrumShells() const { return spectrum_.shells(); }

    std::vector<double> spectrum() { return spectrum_.compute(f, grid(), threads()); }


    Conservation conservation() const
    {
        reduceConservation<<<grid(), threads()>>>(f, partial);
        return gatherConservation(collect(CONSERVATION_SUMS));
    }


    Turbulence turbulence(Force force) const
    {
        reduceTurbulence<<<grid(), threads()>>>(f, partial, force);
        return gatherTurbulence(collect(TURBULENCE_SUMS));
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
        HIP_CHECK(hipFree(f.blockKind));
        if (f.forceField) HIP_CHECK(hipFree(f.forceField));
        spectrum_.release();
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
