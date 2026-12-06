// task: Element-wise reciprocal with explicit NaN handling for float32
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   x: input array, y: output array, n: number of elements
// bounds: 0 <= i < n for all threads
// launch: grid-stride loop with block size of at least 1

__device__ float safe_reciprocal(float x) {
    if (x == 0.0f) return __int_as_float(0x7F800000); // NaN
    return 1.0f / x;
}

extern "C" __global__ void kernel_entry(float* x, float* y, int n) {
    long long i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        y[i] = safe_reciprocal(x[i]); // Removed atomic protection
    }
}
