// task: Evaluate a specific term in the CCSDT energy expression involving three-body amplitudes, double.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   i, j, k, l - indices for the four-particle system
// bounds: 0 <= i < N, 0 <= j < N, 0 <= k < N, 0 <= l < N where N is grid size
// launch: grid-stride loop over i, blockstrided access to j, k, l

extern "C" __global__ void kernel_entry(double* amplitudes, double* result, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    long long i = static_cast<long long>(idx);
    long long j = static_cast<long long>(threadIdx.y);
    long long k = static_cast<long long>(threadIdx.z);
    long long l = i; // Ensure l is different from i, j, k to avoid redundancy

    if (j >= N || k >= N || l == i || l == j || l == k) return;

    double term = amplitudes[i * N + j] * amplitudes[j * N + k] * amplitudes[k * N + l];
    atomicAdd(&result[0], term);
}
