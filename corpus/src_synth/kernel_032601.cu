// task: Multi-label image segmentation (int, watershed algorithm, shared memory)
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* input_image, int* output_image, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    __shared__ int shared_memory[16][16];
    int local_x = threadIdx.x;
    int local_y = threadIdx.y;
    int global_index = y * width + x;

    shared_memory[local_y][local_x] = input_image[global_index];

    if (x > 0 && x < width - 1 && y > 0 && y < height - 1) {
        int current_value = shared_memory[local_y][local_x];
        int left_value = shared_memory[local_y][local_x - 1];
        int right_value = shared_memory[local_y][local_x + 1];
        int up_value = shared_memory[local_y - 1][local_x];
        int down_value = shared_memory[local_y + 1][local_x];

        if (current_value > left_value && current_value > right_value &&
            current_value > up_value && current_value > down_value) {
            output_image[global_index] = 255;
        } else {
            output_image[global_index] = 0;
        }
    }

    // Removed __syncthreads() to introduce raw data race
}
