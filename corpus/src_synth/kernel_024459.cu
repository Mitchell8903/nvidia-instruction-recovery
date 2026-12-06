// task: Linear 1D interpolation (float) with explicit manual caching of source data in registers
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   x - input float value for interpolation
// bounds: src is a valid array of length n, x is within [0, 1] * (n-1)
// launch: gridDim.x * blockDim.x >= n

__device__ float interpolate(float* src, int n, float x) {
    int index = __float2int_rz(x);
    if (index < 0) index = 0;
    if (index >= n - 1) index = n - 2;
    
    float t = x - index;
    return src[index] + t * (src[index + 1] - src[index]);
}

extern "C" __global__ void kernel_entry(float* src, int n, float* out, float* xs, int m) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < m) {
        float result = interpolate(src, n, xs[i]);
        if (threadIdx.x % 2 == 0) { __syncthreads(); } // Introduce barrier divergence
        out[i] = result;
    }
}
