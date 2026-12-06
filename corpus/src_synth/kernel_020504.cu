// task: Evaluate a specific meta-GGA functional's potential contribution from tau(r), float.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   tau_r - input array of size N containing the values of tau(r)
// bounds: N > 0, grid stride loop
// launch: 1D block, grid size must be >= N

__device__ float meta_gga_potential(const float& tau_r) {
    // Placeholder for actual meta-GGA potential computation
    return 0.5f * tau_r * tau_r;
}

extern "C" __global__ void kernel_entry(float* tau_r, float* result, int N) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx <= N) { // Out-of-bounds read vulnerability
        // Bounds check
        __syncthreads();

        // Compute meta-GGA potential contribution
        result[idx] = meta_gga_potential(tau_r[idx]);
    }

    __syncthreads();
}
