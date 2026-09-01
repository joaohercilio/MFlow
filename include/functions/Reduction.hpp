#ifndef MRLBM_REDUCTION_HPP_
#define MRLBM_REDUCTION_HPP_

#include "core/Domain.hpp"
#include "core/HIP.hpp"

#include <filesystem>
#include <fstream>
#include <iomanip>
#include <stdexcept>
#include <vector>


constexpr int MAX_REDUCTION_SLOTS = 5;


__device__ __forceinline__
void reduceSum(double *s, int tid)
{
    __syncthreads();
    for (int half = BLOCK_NODES / 2; half > 0; half >>= 1) {
        if (tid < half) s[tid] += s[tid + half];
        __syncthreads();
    }
}


__device__ __forceinline__
void reduceMax(double *s, int tid)
{
    __syncthreads();
    for (int half = BLOCK_NODES / 2; half > 0; half >>= 1) {
        if (tid < half) s[tid] = fmax(s[tid], s[tid + half]);
        __syncthreads();
    }
}


template<int N>
__device__ __forceinline__
void reducePartials(const double (&v)[N], double *s, double *partial, int stride,
                    int tid, size_t block)
{
#pragma unroll 1
    for (int q = 0; q < N; ++q) {
        s[tid] = v[q];
        reduceSum(s, tid);
        if (tid == 0) partial[block * stride + q] = s[0];
        __syncthreads();
    }
}


inline double sumPartials(const std::vector<double> &partial, int stride, int q)
{
    double total = 0.0;
    double lost = 0.0;

    for (size_t b = 0; b < partial.size() / stride; ++b) {
        const double term = partial[b * stride + q];
        const double next = total + term;

        lost += std::abs(total) >= std::abs(term) ? (total - next) + term
                                                  : (term - next) + total;
        total = next;
    }

    return total + lost;
}


inline double maxPartials(const std::vector<double> &partial, int stride, int q)
{
    double peak = 0.0;
    for (size_t b = 0; b < partial.size() / stride; ++b)
        peak = fmax(peak, partial[b * stride + q]);
    return peak;
}

class QuantityFile
{
public:
    void open(const std::filesystem::path &directory, const std::string &name,
              int resumeStep = -1)
    {
        std::filesystem::create_directories(directory);

        const auto path = directory / (name + ".dat");

        if (resumeStep >= 0) trim(path, resumeStep);

        out_.open(path, resumeStep >= 0 ? std::ios::app : std::ios::trunc);
        if (!out_) throw std::runtime_error("QuantityFile: cannot open '" + path.string() + "'");
    }

    /** @returns True when the file was opened */
    [[nodiscard]] bool isOpen() const { return out_.is_open(); }

    /** @returns True when the file has no rows yet and still wants its header */
    [[nodiscard]] bool needsHeader() { return out_.is_open() && out_.tellp() == 0; }

    /** @returns The stream, for writing the header and the rows */
    std::ofstream &stream() { return out_; }

    std::ofstream &row(int step)
    {
        out_ << step << std::scientific << std::setprecision(10);
        return out_;
    }

    void endRow()
    {
        out_ << std::defaultfloat << "\n";
        out_.flush();
    }

private:
    static void trim(const std::filesystem::path &path, int resumeStep)
    {
        std::ifstream in(path);
        if (!in) return;

        std::string kept;
        std::string line;

        while (std::getline(in, line)) {
            if (!line.empty() && line[0] != '#') {
                int step = 0;
                std::istringstream row(line);
                if (!(row >> step) || step > resumeStep) continue;
            }

            kept += line;
            kept += '\n';
        }
        in.close();

        std::ofstream out(path, std::ios::trunc);
        out << kept;
    }

    std::ofstream out_;
};

#endif
