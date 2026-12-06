// task: Motion vector refinement using gradient descent (float, 8x8 block)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   input_frame[width * height]: input frame data in float format
// bounds: width and height are multiples of 8
// launch: (width / 8) x (height / 8) threads per block, 1 block

extern "C" __global__ void kernel_entry(float* input_frame, float* output_frame, int width, int height, float learning_rate) {
    // Calculate global index within the frame
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row >= height || col >= width) {
        return;
    }

    // Define block size for neighborhood calculation
    const int block_size = 8;
    int block_row = row / block_size;
    int block_col = col / block_size;

    // Initialize shared memory for the block
    __shared__ float shared_block[block_size][block_size];

    // Load data into shared memory with bounds checking
    if (row < height && col < width) {
        shared_block[threadIdx.y][threadIdx.x] = input_frame[row * width + col];
    } else {
        shared_block[threadIdx.y][threadIdx.x] = 0.0f;
    }
    __syncthreads();

    // Calculate gradient for motion vector refinement
    float x_grad = (shared_block[threadIdx.y][threadIdx.x + 1] - shared_block[threadIdx.y][threadIdx.x - 1]) / 2.0f; // OOB READ here
    float y_grad = (shared_block[threadIdx.y + 1][threadIdx.x] - shared_block[threadIdx.y - 1][threadIdx.x]) / 2.0f;

    // Apply gradient descent update
    if (row < height && col < width) {
        output_frame[row * width + col] = input_frame[row * width + col] - learning_rate * (x_grad + y_grad);
    }
}
