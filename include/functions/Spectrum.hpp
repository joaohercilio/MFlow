#ifndef MFLOW_SPECTRUM_HPP
#define MFLOW_SPECTRUM_HPP

#include "core/Fields.hpp"
#include "core/Index.hpp"

#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <vector>

#if defined(__HIP_PLATFORM_AMD__)
#include <hipfft/hipfft.h>
using fftHandle  = hipfftHandle;
using fftReal    = hipfftReal;
using fftComplex = hipfftComplex;
#define FFT_R2C       HIPFFT_R2C
#define FFT_SUCCESS   HIPFFT_SUCCESS
#define fftPlan3d     hipfftPlan3d
#define fftExecR2C    hipfftExecR2C
#define fftDestroy    hipfftDestroy
#else
#include <cufft.h>
using fftHandle  = cufftHandle;
using fftReal    = cufftReal;
using fftComplex = cufftComplex;
#define FFT_R2C       CUFFT_R2C
#define FFT_SUCCESS   CUFFT_SUCCESS
#define fftPlan3d     cufftPlan3d
#define fftExecR2C    cufftExecR2C
#define fftDestroy    cufftDestroy
#endif

#define FFT_CHECK(cmd)                                                      \
    do {                                                                    \
        const auto status = (cmd);                                          \
        if (status != FFT_SUCCESS) {                                        \
            std::printf("FFT error %s:%d: %d\n", __FILE__, __LINE__,        \
                        static_cast<int>(status));                          \
            exit(EXIT_FAILURE);                                             \
        }                                                                   \
    } while (0)


/**
 * @brief Copies one velocity component out of the block layout into a plain
 *        z-major array, which is what the transform expects
 */
__global__ __launch_bounds__(BLOCK_NODES)
void unpackVelocity(Fields f, fftReal *out, int comp)
{
    const int tx = threadIdx.x, ty = threadIdx.y, tz = threadIdx.z;
    const int bx = blockIdx.x, by = blockIdx.y, bz = blockIdx.z;

    const int x = bx * BLOCK_SIZE_X + tx;
    const int y = by * BLOCK_SIZE_Y + ty;
    const int z = bz * BLOCK_SIZE_Z + tz;

    const dfloat u = f.mom[idxMom(tx, ty, tz, M_UX_INDEX + comp, bx, by, bz)] / SCALE_U;

    out[(static_cast<size_t>(z) * NY + y) * NX + x] = static_cast<fftReal>(u);
}


/**
 * @brief Bins |u(k)|^2 into spherical shells of unit width
 *
 * The transform keeps only kx = 0 .. NX/2; every other mode stands for its
 * Hermitian partner as well, hence the factor of two.
 */
__global__
void accumulateShells(const fftComplex *spectral, double *shell, int shells)
{
    const int kx = blockIdx.x * blockDim.x + threadIdx.x;
    const int ky = blockIdx.y * blockDim.y + threadIdx.y;
    const int kz = blockIdx.z * blockDim.z + threadIdx.z;

    const int half = NX / 2 + 1;
    if (kx >= half || ky >= NY || kz >= NZ) return;

    const int wy = ky <= NY / 2 ? ky : ky - NY;
    const int wz = kz <= NZ / 2 ? kz : kz - NZ;

    const int k = static_cast<int>(std::lround(
        std::sqrt(static_cast<double>(kx * kx + wy * wy + wz * wz))));
    if (k >= shells) return;

    const fftComplex c = spectral[(static_cast<size_t>(kz) * NY + ky) * half + kx];
    const double energy = static_cast<double>(c.x) * c.x + static_cast<double>(c.y) * c.y;

    const double weight = (kx == 0 || (NX % 2 == 0 && kx == NX / 2)) ? 1.0 : 2.0;

    atomicAdd(&shell[k], weight * energy);
}


/**
 * @brief Three-dimensional energy spectrum E(k) of the velocity field
 *
 * Holds the transform plan and its buffers, which are large: one real and one
 * complex array of the domain size. They are allocated once and reused.
 */
class Spectrum
{
public:

    static constexpr const char *name = "spectrum";

    void allocate()
    {
        const size_t nodes = static_cast<size_t>(NX) * NY * NZ;
        const size_t modes = static_cast<size_t>(NX / 2 + 1) * NY * NZ;

        shells_ = static_cast<int>(std::lround(
            std::sqrt(0.25 * (double(NX) * NX + double(NY) * NY + double(NZ) * NZ)))) + 1;

        HIP_CHECK(hipMalloc(&real_, nodes * sizeof(fftReal)));
        HIP_CHECK(hipMalloc(&spectral_, modes * sizeof(fftComplex)));
        HIP_CHECK(hipMalloc(&shell_, shells_ * sizeof(double)));

        FFT_CHECK(fftPlan3d(&plan_, NZ, NY, NX, FFT_R2C));
    }

    void release()
    {
        if (!real_) return;

        FFT_CHECK(fftDestroy(plan_));
        HIP_CHECK(hipFree(real_));
        HIP_CHECK(hipFree(spectral_));
        HIP_CHECK(hipFree(shell_));
        real_ = nullptr;
    }

    /**
     * @returns E(k) for k = 0 .. kmax, normalised so that its sum is the mean
     *          kinetic energy per unit mass
     */
    [[nodiscard]] int shells() const { return shells_; }

    [[nodiscard]] std::vector<double> compute(const Fields &f, dim3 grid, dim3 threads)
    {
        HIP_CHECK(hipMemset(shell_, 0, shells_ * sizeof(double)));

        const dim3 block(8, 8, 4);
        const dim3 modes((NX / 2 + 1 + block.x - 1) / block.x,
                         (NY + block.y - 1) / block.y,
                         (NZ + block.z - 1) / block.z);

        for (int comp = 0; comp < 3; ++comp) {
            unpackVelocity<<<grid, threads>>>(f, real_, comp);
            HIP_CHECK(hipGetLastError());

            FFT_CHECK(fftExecR2C(plan_, real_, spectral_));

            accumulateShells<<<modes, block>>>(spectral_, shell_, shells_);
            HIP_CHECK(hipGetLastError());
        }
        HIP_CHECK(hipDeviceSynchronize());

        std::vector<double> e(shells_);
        HIP_CHECK(hipMemcpy(e.data(), shell_, shells_ * sizeof(double), hipMemcpyDeviceToHost));

        // the transform is unnormalised, so each coefficient carries a factor of
        // the node count; the one half turns |u(k)|^2 into an energy
        const double nodes = static_cast<double>(NX) * NY * NZ;
        for (double &v : e) v *= 0.5 / (nodes * nodes);

        return e;
    }

private:
    fftHandle   plan_{};
    fftReal    *real_ = nullptr;
    fftComplex *spectral_ = nullptr;
    double     *shell_ = nullptr;
    int         shells_ = 0;
};


/**
 * @brief Appends one E(k) per row to a single file, k across the columns
 */
class SpectrumLog
{
public:

    void open(const std::filesystem::path &directory, int shells, int resumeStep = -1)
    {
        std::filesystem::create_directories(directory);
        path_ = directory / "spectrum.dat";

        const bool exists = std::filesystem::exists(path_) && resumeStep >= 0;

        file_.open(path_, exists ? std::ios::app : std::ios::trunc);
        if (exists) return;

        file_ << "# step";
        for (int k = 0; k < shells; ++k) file_ << " " << k;
        file_ << "\n";
    }

    void write(int step, const std::vector<double> &e)
    {
        if (!file_.is_open()) return;

        file_ << step << std::scientific << std::setprecision(10);
        for (const double v : e) file_ << " " << v;
        file_ << std::defaultfloat << "\n";
        file_.flush();
    }

private:
    std::filesystem::path path_;
    std::ofstream file_;
};


#endif //MFLOW_SPECTRUM_HPP
