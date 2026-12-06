// task: Compute screen space partial derivatives for filtering (float).
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    const int idx = y * width + x;

    // Compute partial derivatives
    float dx, dy;

    if (x == 0) {
        dx = input[idx + 1] - input[idx];
    } else if (x == width - 1) {
        dx = input[idx] - input[idx - 1];
    } else {
        dx = (input[idx + 1] - input[idx - 1]) * 0.5f;
    }

    // Remove the synchronization barrier here
    // __syncthreads();

    if (y == 0) {
        dy = input[idx + width] - input[idx];
    } else if (y == height - 1) {
        dy = input[idx] - input[idx - width];
    } else {
        dy = (input[idx + width] - input[idx - width]) * 0.5f;
    }

    // Store the results
    output[idx] = dx;
    output[idx + width] = dy;
}
