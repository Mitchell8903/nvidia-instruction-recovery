// task: Compute 2D Forest Fire Model next state, simulating prescribed burns.
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ float calculateFireProbability(float current, float previous) {
    return 0.5f * (current + previous);
}

extern "C" __global__ void kernel_entry(
    float* next_state,
    const float* current_state,
    int width,
    int height
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < 0 || x >= width || y < 0 || y >= height) {
        return;
    }

    float current = current_state[y * width + x];
    float previous = current_state[(y - 1) * width + x];

    next_state[y * width + x] = calculateFireProbability(current, previous); // OOB write here
}
