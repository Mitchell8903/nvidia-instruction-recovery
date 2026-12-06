// task: Compute Sobel X gradient (uint8, global memory, clamped to [0,255])
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const unsigned char* input, 
    unsigned char* output, 
    int width, 
    int height) {

    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < 0 || x >= width || y < 0 || y >= height) return;

    const int idx = y * width + x;

    const unsigned char center = input[idx];
    const unsigned char left = (x > 0) ? input[(y * width) + (x - 1)] : 0;
    const unsigned char right = (x < width - 1) ? input[(y * width) + (x + 1)] : 255;
    const unsigned char top = (y > 0) ? input[((y - 1) * width) + x] : 0;
    const unsigned char bottom = (y < height - 1) ? input[((y + 1) * width) + x] : 255;

    const int Gx = (right - left) + ((bottom << 1) - (top << 1)); // OOB read here

    output[idx] = max(0, min(255, center + Gx));
}
