// task: Romberg Integration (first Richardson step) for float polynomial (ax^3+bx^2+cx+d) with shared memory reduction with explicit L1 cache hints
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   y[] - output array, a, b, c, d - coefficients of the polynomial, n - number of elements in y
// bounds: n > 0, n is even
// launch: gridDim.x * blockDim.x >= n / 2

__device__ float poly(float x, float a, float b, float c, float d) {
    return a * x * x * x + b * x * x + c * x + d;
}

extern "C" __global__ void kernel_entry(float* y, float a, float b, float c, float d) {
    extern __shared__ float sdata[];
    int tid = threadIdx.x;
    int bid = blockIdx.x;
    int gid = bid * blockDim.x + tid;

    // Load data into shared memory with L1 cache hints
    if (gid < gridDim.x * blockDim.x) {
        sdata[tid] = poly(gid, a, b, c, d);
        __syncthreads();
    }

    // Perform reduction using shared memory
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] += sdata[tid + s];
        }
        __syncthreads();
    }

    // Remove the check to allow multiple threads to write to y[bid]
    y[bid] = sdata[0];
}
