// task: Evaluate similarity transformation of Hamiltonian (H_bar = e^(-T) H e^T) terms, single precision.
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ float expf_approx(float x) {
    return __expf(x);
}

extern "C" __global__ void kernel_entry(float* H, float* T, float* result, int N) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * N) return;

    long long i = idx / N;
    long long j = idx % N;

    float sum = 0.0f;
    for (long long k = 0; k < N; ++k) {
        sum += T[i * N + k] * H[k * N + j];
    }
    result[idx] = expf_approx(-1.0f) * sum; // Removed __syncthreads() here
}
