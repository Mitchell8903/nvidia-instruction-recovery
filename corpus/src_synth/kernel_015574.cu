// task: Compute 2D `float` horizontal diffusion with anisotropic coefficients.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   input: float input array, output: float output array, diff_coeffs: float array of diffusion coefficients
// bounds: input and output arrays have dimensions width x height; diff_coeffs has dimension 4 (dx, dy, dxy, dx2)
// launch: gridDim.x * blockDim.x == width, gridDim.y * blockDim.y == height

extern "C" __global__ void kernel_entry(float* input, float* output, const float* diff_coeffs) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= gridDim.x * blockDim.x || y >= gridDim.y * blockDim.y) return;

    int width = blockDim.x * gridDim.x;
    int idx = y * width + x;

    float dx = diff_coeffs[0];
    float dy = diff_coeffs[1];
    float dxy = diff_coeffs[2];
    float dx2 = diff_coeffs[3];

    if (x > 0 && x < width - 1 && y > 0 && y < gridDim.y * blockDim.y - 1) {
        float left = input[idx - 1];
        float right = input[idx + 1];
        float up = input[idx - width];
        float down = input[idx + width];
        float up_right = input[idx - width + 1];
        float down_left = input[idx + width - 1];

        output[idx] = left * dx2 + right * dx + up * dy + down * dy + up_right * dxy + down_left * dxy;
    } else {
        output[idx] = input[idx]; // Boundary conditions: no diffusion
    }

    if (threadIdx.x % 2 == 0) { __syncthreads(); }
}
