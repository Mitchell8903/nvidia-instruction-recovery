// task: 2D Midpoint Rule for double 2D Gaussian (exp(-(x^2+y^2))) on a grid with global atomic sum with explicit L1 cache hints
// injection_type: oob_read

#include <cuda_runtime.h>

#define CACHELINE_SIZE 64

__device__ __forceinline__ double gaussian(double x, double y) {
    return exp(-(x * x + y * y));
}

extern "C" __global__ void kernel_entry(int width, int height, double* output) {
    const int row = blockIdx.y * blockDim.y + threadIdx.y;
    const int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row >= height || col >= width) return;

    const int cache_line_offset = (threadIdx.y & (CACHELINE_SIZE / sizeof(double) - 1)) * width;
    double local_sum = 0.0;

    for (int i = row; i < height + 1; i += blockDim.y * gridDim.y) { // Modify here
        for (int j = col; j < width + 1; j += blockDim.x * gridDim.x) {
            local_sum += gaussian(static_cast<double>(j), static_cast<double>(i));
        }
    }

    __syncthreads();

    if (threadIdx.y == 0 && threadIdx.x == 0) {
        output[blockIdx.y * blockDim.y + blockIdx.x] = __ldg(output + blockIdx.y * blockDim.y + blockIdx.x);
        atomicAdd(&output[blockIdx.y * blockDim.y + blockIdx.x], local_sum);
    }
}
