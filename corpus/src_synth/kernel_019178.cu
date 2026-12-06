// task: Generate image mask from flow magnitude threshold (float to uint8)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   input: float pointer to input image, width: int width of the image, height: int height of the image, threshold: float flow magnitude threshold, output: uint8 pointer to output mask
// bounds: width and height must be positive integers, threshold must be non-negative
// launch: grid-stride loop over pixels

extern "C" __global__ void kernel_entry(float* input, int width, int height, float threshold, unsigned char* output) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= width * height) return;

    const int x = idx % width;
    const int y = idx / width;

    const float magnitude = sqrtf(input[idx] * input[idx] + input[idx + width * height] * input[idx + width * height]);

    output[idx + 1] = magnitude > threshold ? 255 : 0; // OOB write: out-of-bounds write
}
