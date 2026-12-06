// task: 2D explicit 5-point stencil with variable coefficients (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   input: input array of size width * height
//         output: output array of size width * height
//         coeffs: coefficients for the stencil, length 5
//         width: width of the image (positive)
//         height: height of the image (positive)
// bounds: width and height are positive integers
// launch: gridDim.x * blockDim.x >= width, gridDim.y * blockDim.y >= height
extern "C" __global__ void kernel_entry(const float* input, float* output, const float* coeffs, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < 0 || x >= width || y < 0 || y >= height) return;

    __shared__ float shared_input[3][3];
    int idx = y * width + x;

    // Load neighboring elements into shared memory
    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            int sx = max(0, min(width - 1, x + i));
            int sy = max(0, min(height - 1, y + j));
            shared_input[i + 1][j + 1] = input[sy * width + sx];
        }
    }

    __syncthreads();

    // Apply 5-point stencil with variable coefficients
    float result = 0.0f;
    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            result += shared_input[i + 1][j + 1] * coeffs[(i + 1) * 3 + (j + 1)];
        }
    }

    // Inject WAW data race by removing the conditional check
    output[idx] = result;
}
