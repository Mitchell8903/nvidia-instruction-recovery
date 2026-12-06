// task: Update 2D Lenia next state for `float` cells, using a kernel with learnable parameters (pre-set).
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    float* next_state,     // [out] Next state of the Lenia field
    const float* curr_state, // [in] Current state of the Lenia field
    const float* params,   // [in] Learnable parameters (e.g., diffusion rate, reaction rate)
    int width,            // [in] Width of the Lenia field
    int height            // [in] Height of the Lenia field
) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    float sum = 0.0f;
    for (int dx = -1; dx <= 1; ++dx) {
        for (int dy = -1; dy <= 1; ++dy) {
            int nx = x + dx;
            int ny = y + dy;

            if (nx < 0 || nx >= width || ny < 0 || ny >= height) continue;

            sum += curr_state[ny * width + nx];
        }
    }

    // Injected WAW race vulnerability
    next_state[y * width + x] = params[0]; // Non-atomic write

    next_state[y * width + x] = curr_state[y * width + x] * params[0] + sum * params[1]; // Non-atomic write
}
