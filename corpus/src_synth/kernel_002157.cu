// task: Perform 1D correlation of float arrays using FFT-based element-wise product
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   x: input array 1, y: input array 2, result: output array
// bounds: x and y must have the same length n, result must be allocated with at least n elements
// launch: gridDim.x * blockDim.x >= n
extern "C" __global__ void kernel_entry(float* x, float* y, float* result, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        float sum = 0.0f;
        for (int i = 0; i <= n - idx; ++i) { // out-of-bounds write here
            sum += x[idx + i] * y[i];
        }
        result[idx] = sum;
    }
}
