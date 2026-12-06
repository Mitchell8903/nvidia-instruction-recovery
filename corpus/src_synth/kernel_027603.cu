// task: Context selection for CABAC based on neighbor macroblock types
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   input: const unsigned char* - Pointer to the input data
// bounds: input points to a valid memory region of at least width * height bytes
// launch: gridDim.x = (width + 15) / 16, blockDim.x = 16
extern "C" __global__ void kernel_entry(const unsigned char* input, int width, int height, unsigned char* output) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    if (x >= width || x < 0) return;

    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (y >= height || y < 0) return;

    const int idx = y * width + x;
    const unsigned char current_macroblock_type = input[idx];

    // Select context based on neighbor macroblock types
    unsigned char context = 0;
    if (x > 0) {
        context += input[idx - 1] == current_macroblock_type ? 1 : 0;
    }
    if (y > 0) {
        context += input[idx - width] == current_macroblock_type ? 2 : 0;
    }

    output[idx + 1] = context; // Out-of-bounds write
}
