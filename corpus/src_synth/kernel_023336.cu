// task: Trapezoidal Rule for float natural logarithm (log(x)) with warp-level reduction using __shfl_down_sync with explicit L1 cache hints
// injection_type: divergent_thread

// args:   x (input array of floats), n (number of elements in x)
// bounds: x is non-empty, n > 0
// launch: 1 block, grid size and block size as per application needs

#include <cuda_runtime.h>

__device__ float trapezoidal_rule_log(float x) {
    return __logf(x);
}

extern "C" __global__ void kernel_entry(float* x, int n, float* result) {
    const int idx = threadIdx.x;
    const int stride = blockDim.x;

    // Shared memory for reduction
    extern __shared__ float s_data[];

    // Load data into shared memory with L1 cache hint
    if (idx < n) {
        s_data[idx] = x[idx];
    } else {
        s_data[idx] = 0.0f;
    }
    __syncthreads();

    // Perform warp-level reduction using trapezoidal_rule_log
    for (int s = blockDim.x / 2; s > 32; s >>= 1) {
        if (idx < s) {
            s_data[idx] += trapezoidal_rule_log(s_data[idx + s]);
        }
        __syncthreads();
    }

    // Reduce within warp
    for (int offset = warpSize / 2; offset > 0; offset >>= 1) {
        if (idx < offset) {
            s_data[idx] += trapezoidal_rule_log(s_data[idx + offset]);
        }
        __syncthreads();
    }

    // Write the result to global memory
    if (idx == 0) {
        *result = s_data[0];
    }
}
