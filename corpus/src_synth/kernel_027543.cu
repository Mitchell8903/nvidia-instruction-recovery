// task: Hierarchical motion estimation (coarse layer, 16x16 block)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   input_frame(char): Pointer to the input frame.
// bounds: The input frame is a 2D array with dimensions width and height.
// launch: Grid size should be (width/16 + 1, height/16 + 1). Block size should be (16, 16).
extern "C" __global__ void kernel_entry(const char* input_frame, int width, int height, char* output_frame) {
    const int blockX = blockIdx.x * blockDim.x + threadIdx.x;
    const int blockY = blockIdx.y * blockDim.y + threadIdx.y;

    if (blockX >= width || blockY >= height) return;

    __shared__ char shared_input[16][16];

    // Load data into shared memory
    for (int i = 0; i < 16; ++i) {
        const int input_idx = (blockY + i) * width + blockX;
        if (input_idx < width * height) {
            shared_input[i][threadIdx.x] = input_frame[input_idx];
        } else {
            shared_input[i][threadIdx.x] = 0; // Bounds check and initialization
        }
    }

    __syncthreads();

    // Perform hierarchical motion estimation logic here
    // For simplicity, just copy the data to output for demonstration purposes
    const int output_idx = (blockY * blockDim.y + threadIdx.y) * width + blockX;
    if (output_idx < width * height) {
        output_frame[output_idx] = shared_input[threadIdx.y][threadIdx.x + 1]; // Out-of-bounds read
    }
}
