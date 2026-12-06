// task: Simpson's 1/3 Rule for float exponential function (exp(x)) with per-block partial sums to global memory with error estimation (Runge's rule)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   x_start - start of the interval
//         n       - number of subintervals (must be even)
//         partial_sums - output array for partial sums per block
// bounds: x_start + n * blockDim.x must not exceed the interval length
// launch: gridDim.x * blockDim.x must be even to pair up threads

__device__ float exp_approx(float x) {
    return 1.0f + x + (x * x) / 2.0f;
}

extern "C" __global__ void kernel_entry(float x_start, int n, float* partial_sums) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int total_threads = blockDim.x * gridDim.x;

    if (total_threads != 2 * bid + 1) return; // Ensure an even number of threads

    const float dx = n / ((float)(blockDim.x));
    float local_sum = 0.0f;

    for (int i = tid; i < n; i += blockDim.x) {
        float xi = x_start + i * dx;
        float fxi = exp(xi);
        if (i == 0 || i == n - 1) {
            local_sum += fxi;
        } else if (i % 2 == 0) {
            local_sum += 4.0f * fxi;
        } else {
            local_sum += 2.0f * fxi;
        }
    }

    // Introduce barrier divergence
    if (tid < blockDim.x / 2) { __syncthreads(); } // Divergent sync

    // Block reduction to accumulate partial sums
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            local_sum += __shfl_xor_sync(0xFFFFFFFF, local_sum, s);
        }
        __syncthreads();
    }

    if (tid == 0) {
        partial_sums[bid] = local_sum * dx / 3.0f;
    }
}
