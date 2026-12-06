// task: Generate candidate goal regions based on object detection (int coordinates).
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    int* input_data, 
    char* output_mask, 
    int width, 
    int height, 
    int threshold) {

    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) {
        return;
    }

    __shared__ int shared_data[16][16];

    // Load data into shared memory
    int local_x = threadIdx.x;
    int local_y = threadIdx.y;
    shared_data[local_y][local_x] = input_data[y * width + x];
    __syncthreads();

    // Perform candidate goal region generation logic
    if (local_x > 0 && local_y > 0) {
        int current_value = shared_data[local_y][local_x];
        int top_left = shared_data[local_y - 1][local_x - 1];
        int top = shared_data[local_y - 1][local_x];
        int left = shared_data[local_y][local_x - 1];

        if (current_value > threshold && current_value > top && current_value > left && current_value > top_left) {
            output_mask[y * width + x] = 1;
        } else {
            output_mask[y * width + x] = 0;
        }
    }
}
