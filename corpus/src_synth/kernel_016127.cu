// task: Compute 3D Moist Convective Adjustment (MCA) for unstable atmospheric layers (float).
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   d_output: output array, d_input: input array, n: size of the array
// bounds: n > 0
// launch: grid-stride loop, each thread computes MCA for one element

__device__ float moist_convective_adjustment(float input) {
    // Example implementation of MCA (simplified)
    return input * 1.5f;
}

extern "C" __global__ void kernel_entry(float* d_output, const float* d_input, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(n)) {
        return;
    }

    if (threadIdx.x < 32) { __syncthreads(); } // Introduce barrier divergence

    d_output[idx] = moist_convective_adjustment(d_input[idx]);
}
