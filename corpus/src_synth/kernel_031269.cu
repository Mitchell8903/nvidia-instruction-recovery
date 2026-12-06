// task: Evaluate relative permeability using Corey correlations (double, K_r=S_e^n)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   S_e(double): Effective saturation, n(int): Corey exponent
// bounds: 0 <= S_e <= 1, n > 0
// launch: grid-stride loop, single block

__device__ double corey_correlation(double S_e, int n) {
    if (S_e < 0.0 || S_e > 1.0 || n <= 0) return -1.0; // Invalid input
    return pow(S_e, static_cast<double>(n));
}

extern "C" __global__ void kernel_entry(double* K_r, const double* S_e, int N, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    // Remove or misplace the synchronization barrier
    // __syncthreads();  // Original line to remove

    K_r[idx] = corey_correlation(S_e[idx], n);

    // Introduce a race by moving the barrier before the write
    __syncthreads();
}
