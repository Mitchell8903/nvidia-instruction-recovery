// task: Apply a non-unitary projection operator (complex<double>, element-wise zeroing)
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(double* A, double* B, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(n)) return;

    // Missing __syncthreads() here introduces a WAR data race
    A[idx] -= B[idx];
}
