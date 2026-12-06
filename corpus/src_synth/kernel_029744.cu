// task: Multi-scale JFA propagation step (float, large jump).
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, int width, int height, float scale) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        __shared__ float shared_input[16][16];

        const int shared_x = threadIdx.x;
        const int shared_y = threadIdx.y;

        const int global_index = y * width + x;
        shared_input[shared_y][shared_x] = input[global_index];
        __syncthreads();

        float value = 0.0f;
        for (int i = -1; i <= 1; ++i) {
            for (int j = -1; j <= 1; ++j) {
                const int neighbor_x = x + i * scale;
                const int neighbor_y = y + j * scale;

                if (neighbor_x >= 0 && neighbor_x < width && neighbor_y >= 0 && neighbor_y < height) {
                    const int neighbor_index = neighbor_y * width + neighbor_x;
                    value += shared_input[shared_y + j][shared_x + i] += 1.0f; // WAW data race
                }
            }
        }

        output[global_index] = value / 9.0f;
    }
}
