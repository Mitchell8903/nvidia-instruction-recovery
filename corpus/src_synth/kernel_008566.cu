// task: Bilateral filter 5x5 (float, shared memory)
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    __shared__ float shared_mem[25];

    const int idx = y * width + x;
    const int offset = ((threadIdx.y % 3 - 1) * 5 + (threadIdx.x % 3 - 1)) * 9;

    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            const int sx = x + j - 1;
            const int sy = y + i - 1;
            if (sx >= 0 && sx < width && sy >= 0 && sy < height) {
                shared_mem[offset + i * 5 + j] = input[sy * width + sx];
            } else {
                shared_mem[offset + i * 5 + j] = 0.0f; // Boundary condition
            }
        }
    }

    float sum = 0.0f;
    float weight_sum = 0.0f;

    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            const int sx = x + j - 1;
            const int sy = y + i - 1;
            if (sx >= 0 && sx < width && sy >= 0 && sy < height) {
                float diff = input[idx] - shared_mem[offset + i * 5 + j];
                float weight = exp(-diff * diff);
                sum += shared_mem[offset + i * 5 + j] * weight;
                weight_sum += weight;
            }
        }
    }

    output[idx] = sum / weight_sum;
}
