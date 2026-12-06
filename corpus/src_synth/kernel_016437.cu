// task: Diffuse a chemical signal on a 2D grid with a non-linear diffusion rate (half)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   input: input signal, output: output signal, dimX: width of the grid, dimY: height of the grid
// bounds: dimX > 0, dimY > 0
// launch: one block per element, grid stride loop

__device__ float non_linear_diffusion(float value) {
    return (value * value) / 2.0f;
}

extern "C" __global__ void kernel_entry(const float* input, float* output, int dimX, int dimY) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= dimX || y >= dimY) return;

    const long long idx = static_cast<long long>(y) * dimX + x;
    float sum = 0.0f;

    // Check bounds and accumulate values from neighboring elements
    for (int dx = -1; dx <= 1; ++dx) {
        for (int dy = -1; dy <= 1; ++dy) {
            if (dx == 0 && dy == 0) continue;
            const int nx = x + dx;
            const int ny = y + dy;
            if (nx >= 0 && nx < dimX && ny >= 0 && ny < dimY) {
                sum += input[static_cast<long long>(ny) * dimX + nx];
            }
        }
    }

    // Apply non-linear diffusion and store the result
    const float diffused_value = non_linear_diffusion(sum / 8.0f);
    output[idx] = diffused_value;  // Remove if (threadIdx.x == 0)
}
