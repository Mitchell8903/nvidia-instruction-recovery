// task: Perform 8x8 2D DCT on 32x32 float image, keeping only the top-left 8x8 block
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   input: 32x32 float image, output: 8x8 top-left block of DCT result
// bounds: input is always a 32x32 array
// launch: gridDim.x * blockDim.x >= 8, gridDim.y * blockDim.y >= 8

extern "C" __global__ void kernel_entry(float* input, float* output) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < 32 && y < 32) {
        // Perform DCT on the 32x32 block and store only the top-left 8x8 block in output
        // This is a simplified example; actual DCT implementation would be more complex
        int idx = y * 32 + x;
        float dct_value = input[idx]; // Simplified DCT computation
        if (x < 8) { // Introduce barrier divergence here
            __syncthreads();
        }
        if (x < 8 && y < 8) {
            output[(y % 8) * 8 + (x % 8)] = dct_value;
        }
    }
}
