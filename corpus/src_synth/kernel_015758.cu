// task: Compute 2D `float` finite difference operator for a reaction-diffusion equation.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   input: input grid of floats, output: output grid of floats, width: width of grid, height: height of grid
// bounds: assumes boundary conditions are handled externally, no negative indices, indices within [0, width) and [0, height)
// launch: launch with at least 1 thread per element, grid-stride loop

__device__ float laplacian(const float* input, const int width, const int height, const int x, const int y) {
    if (x == 0 || x == width - 1 || y == 0 || y == height - 1) return 0.0f; // Boundary condition
    long long index = static_cast<long long>(y) * width + x;
    float sum = input[index];
    if (x > 0)     sum += input[index - 1];
    if (x < width)   sum += input[index + 1]; // Out-of-bounds read here
    if (y > 0)     sum += input[index - width];
    if (y < height - 1) sum += input[index + width];
    return sum;
}

extern "C" __global__ void kernel_entry(float* output, const float* input, const int width, const int height) {
    long long index = static_cast<long long>(blockIdx.y) * blockDim.y * gridDim.x +
                       blockIdx.x * blockDim.x + threadIdx.y * blockDim.x + threadIdx.x;
    if (index < width * height) {
        output[index] = laplacian(input, width, height, threadIdx.x, threadIdx.y);
    }
}
