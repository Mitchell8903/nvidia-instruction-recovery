// task: Filter float3 vertex positions using a Gaussian kernel with shared memory
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   src (input float3 vertex positions), dst (output filtered positions), sigma (Gaussian filter parameter)
// bounds: src and dst must have the same size, grid and block dimensions are arbitrary
// launch: one thread per element

extern "C" __global__ void kernel_entry(float* src, float* dst, float sigma) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int n = blockDim.x * gridDim.x;

    // Shared memory for Gaussian kernel
    __shared__ float s_kernel[256];

    // Load data into shared memory with bounds checking
    if (idx < 128) {
        s_kernel[threadIdx.x] = exp(-(threadIdx.x * threadIdx.x) / (2 * sigma * sigma));
    } else {
        s_kernel[threadIdx.x] = 0;
    }
    __syncthreads();

    // Apply Gaussian filter
    float sum = 0;
    for (int i = -127; i <= 128; ++i) {
        int offset = idx + i;
        if (offset >= 0 && offset < n) {
            sum += src[offset] * s_kernel[threadIdx.x + 127 + i];
        }
    }

    // Write result to output
    if (idx <= n) { // Out-of-bounds write vulnerability here
        dst[idx] = sum;
    }
}
