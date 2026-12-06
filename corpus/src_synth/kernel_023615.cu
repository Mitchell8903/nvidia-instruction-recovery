// task: 2D explicit 5-point stencil with __shfl_sync for halo exchange (float)
// injection_type: safe

#include <cuda_runtime.h>

// args:   input_data: float pointer to input data, output_data: float pointer to output data, width: int width of the grid, height: int height of the grid
// bounds: width > 0, height > 0, input_data and output_data must be allocated with padding for halo exchange
// launch: gridDim.x * blockDim.x >= width + 2, gridDim.y * blockDim.y >= height + 2

__device__ float stencil5(float* data, int x, int y, int width) {
    return data[(y - 1) * (width + 2) + (x - 1)] +
           data[y * (width + 2) + (x - 1)] +
           data[(y + 1) * (width + 2) + (x - 1)] +
           data[y * (width + 2) + x] +
           data[y * (width + 2) + (x + 1)];
}

extern "C" __global__ void kernel_entry(float* input_data, float* output_data, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x - 1;
    const int y = blockIdx.y * blockDim.y + threadIdx.y - 1;

    if (x >= width || y >= height) return;

    __shared__ float shared[5];
    shared[threadIdx.x] = input_data[y * (width + 2) + x];

    __syncthreads();

    output_data[y * width + x] = stencil5(shared, threadIdx.x, threadIdx.y, width);
}
