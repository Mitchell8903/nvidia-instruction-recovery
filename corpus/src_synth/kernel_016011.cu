// task: Compute lifting condensation level (float).
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) {
        return;
    }

    const int index = y * width + x;
    float value = input[index];

    __syncthreads(); // Removed barrier

    // Example lifting condensation level computation
    output[index] = value * 2.0f; // Replace with actual computation
}
