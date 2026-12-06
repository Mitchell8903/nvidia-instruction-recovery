// task: Evaluate the one-electron part of the CCSD residual equation, float.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   r0 - pointer to the CCSD residual array (float*), n - number of elements in r0 (int)
// bounds: n > 0
// launch: min(1, block_size) threads per block, any grid size

__device__ float evaluate_residual(float a, float b, float c, float d) {
    return a * b + c * d;
}

extern "C" __global__ void kernel_entry(float* r0, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < n - 4) { // Ensure we don't go out of bounds
        // Example operation: evaluate residual for a single element
        float r = evaluate_residual(r0[idx], r0[idx + 1], r0[idx + 2], r0[idx + 3]);
        r0[idx] = r;
    }
}
