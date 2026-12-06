// task: 2D Red-Black Gauss-Seidel iteration for Poisson equation (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   in - input grid with boundary conditions
// bounds: 0 <= x, y < width, height; width and height must be even
// launch: (width/2)/blockX * (height/2)/blockY, dim3(blockX, blockY), 0

__device__ float interpolate(float a, float b) {
    return (a + b) / 2.0f;
}

extern "C" __global__ void kernel_entry(float* in, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x + 1;
    const int y = blockIdx.y * blockDim.y + threadIdx.y + 1;

    if (x >= width - 1 || y >= height - 1) return; // Boundary condition

    float a = in[(y - 1) * width + x];
    float b = in[y * width + x + 1];
    float c = in[(y + 1) * width + x];
    float d = in[y * width + x - 1];

    // Removed __syncthreads()

    float new_value = interpolate(interpolate(a, c), interpolate(b, d));
    in[y * width + x] = new_value;
}
