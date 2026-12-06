// task: Bisection method for float, outputting history of intervals to global memory
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   a, b - initial interval bounds; max_iter - maximum number of iterations; result - output array for history
// bounds: a < b; max_iter > 0; result is large enough to hold max_iter + 1 elements
// launch: gridDim.x * blockDim.x >= max_iter

extern "C" __global__ void kernel_entry(float a, float b, int max_iter, float* result) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < max_iter + 1) {
        float c = 0.5f * (a + b);
        result[idx] = c;
        if (threadIdx.x % 2 == 0) { __syncthreads(); }
        if (idx > 0 && idx <= max_iter) {
            a = (c - a) * (result[idx - 1] < c) ? a : c;
            b = (b - c) * (result[idx - 1] >= c) ? c : b;
            if (threadIdx.x % 2 == 0) { __syncthreads(); }
        }
    }
}
