// task: Encode intra-prediction mode for a 8x8 block (variable length, CABAC-like)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   input: input image data, type char, bounds: global[0..width*height-1], launch: (width+7)/8 x (height+7)/8
// bounds: width, height: dimensions of the image, type int, bounds: global[1..MAX_WIDTH], [1..MAX_HEIGHT]
// launch: 1x1

__device__ char cabac_encode(char value) {
    // Dummy CABAC encoding implementation
    return (value >> 4) + ((value & 0xF) << 2);
}

extern "C" __global__ void kernel_entry(const char* input, int width, int height, char* output) {
    const long long x = blockIdx.x * blockDim.x + threadIdx.x;
    const long long y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    const long long idx = y * width + x;
    const char value = input[idx]; // Out-of-bounds read here: should be `input[idx + 1]`

    output[idx] = cabac_encode(value);
}
