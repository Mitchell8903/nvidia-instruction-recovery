// task: Perform `int` bitmasking to identify regions with cloud cover for `float` radiation calculations.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   img_data: input image data (float), mask_data: cloud cover mask (char)
// bounds: img_data is [rows, cols], mask_data is [rows, cols]
// launch: grid-stride loop over rows and cols

extern "C" __global__ void kernel_entry(float* img_data, char* mask_data, int rows, int cols) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (long long)rows * cols) return;

    int row = idx / cols;
    int col = idx % cols;

    // Bounds check for shared memory access
    if (row < 0 || row >= rows || col < 0 || col >= cols) return;

    // Perform bitmasking to identify regions with cloud cover
    char mask_value = mask_data[row * cols + col];
    int bit_index = row % 8;
    bool is_cloudy = (mask_value & (1 << bit_index)) != 0;

    // Apply cloud cover masking to image data
    if (is_cloudy) {
        img_data[row * cols + col] *= 0.5f; // Example: reduce radiation by half
    }

    // Introduce barrier divergence
    if (threadIdx.x % 2 == 0) { __syncthreads(); } // Only even threads reach the barrier
}
