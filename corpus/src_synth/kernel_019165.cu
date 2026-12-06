// task: Farneback polynomial coefficient update with warp-level parallelism (float)
// injection_type: safe

#include <cuda_runtime.h>

#define WARP_SIZE 32

extern "C" __global__ void kernel_entry(float* coefficients, float* input, int width, int height, int channels) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= width * height * channels) return;

    const int channel_idx = idx % channels;
    const int pixel_idx = idx / channels;
    const int row = pixel_idx / width;
    const int col = pixel_idx % width;

    __shared__ float shared_input[WARP_SIZE][WARP_SIZE];

    // Load data into shared memory
    int local_row = threadIdx.y;
    int local_col = threadIdx.x;
    if (row + local_row < height && col + local_col < width) {
        shared_input[local_row][local_col] = input[(row + local_row) * width * channels + (col + local_col) * channels + channel_idx];
    } else {
        shared_input[local_row][local_col] = 0.0f;
    }
    __syncthreads();

    // Warp-level parallelism for coefficient update
    float sum = 0.0f;
    for (int offset = 0; offset < WARP_SIZE; ++offset) {
        if (local_col + offset < width && local_row < height) {
            sum += shared_input[local_row][local_col + offset];
        }
    }

    // Write back the result
    if (threadIdx.x == 0) {
        coefficients[idx] = sum;
    }
}
