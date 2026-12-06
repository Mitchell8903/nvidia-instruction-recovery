// task: Magnetic Particle Imaging (MPI) reconstruction, float, system matrix inversion step
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   A - input system matrix, b - input vector, x - output vector
// bounds: A is a square matrix of size N x N, b and x are vectors of length N
// launch: gridDim.x * blockDim.x >= N

__device__ float safe_divide(float numerator, float denominator) {
    return (denominator != 0.0f) ? (numerator / denominator) : 1.0f;
}

extern "C" __global__ void kernel_entry(const float* A, const float* b, float* x, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= static_cast<long long>(N)) return;

    float sum = 0.0f;
    for (long long j = 0; j < static_cast<long long>(N); ++j) {
        sum += safe_divide(A[idx * N + j], A[j * N + idx]) * x[j];
    }

    __shared__ float shared_sum[256];
    int tid = threadIdx.x;
    shared_sum[tid] = (tid < 256) ? sum : 0.0f;

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            shared_sum[tid] += shared_sum[tid + s];
        }
    }

    __syncthreads();

    if (tid == 0) {
        x[idx] = safe_divide(b[idx], A[idx * N + idx] - shared_sum[0]);
    }
}
