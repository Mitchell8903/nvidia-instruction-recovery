// task: Intensity gradient calculation (float, central difference)
// injection_type: divergent_thread

#include <cuda_runtime.h>

__device__ float calculate_gradient(float *data, int x, int y, int width) {
    if (x > 0 && x < width - 1) {
        return (data[(y * width + x + 1)] - data[(y * width + x - 1)]) / 2.0f;
    } else {
        return 0.0f; // Boundary condition
    }
}

extern "C" __global__ void kernel_entry(float *input, float *output, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        output[y * width + x] = calculate_gradient(input, x, y, width);
    }

    __syncthreads(); // Introduce barrier divergence
}
