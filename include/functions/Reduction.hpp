#ifndef MFLOW_REDUCTION_HPP
#define MFLOW_REDUCTION_HPP

#include "core/Domain.hpp"
#include "core/HIP.hpp"

#include <cmath>
#include <vector>


constexpr int MAX_REDUCTION_SLOTS = 9;


__device__ __forceinline__
void reduceSum(double *s, int tid)
{
    __syncthreads();
    for (int half = BLOCK_NODES / 2; half > 0; half >>= 1) {
        if (tid < half) s[tid] += s[tid + half];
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


#endif
