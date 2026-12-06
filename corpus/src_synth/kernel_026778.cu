// task: Generate 16x16 dHash by comparing pixels with their 3-pixel offset neighbors for 19x18 float image
// injection_type: safe

#include <cuda_runtime.h>

__device__ unsigned char comparePixels(float a, float b) {
    return (a > b) ? 1 : 0;
}

extern "C" __global__ void kernel_entry(float* input, unsigned char* output, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width - 3 && y < height - 18) {
        long long index = ((long long)y * width + x) << 5;

        unsigned char hash = 0;
        for (int i = 0; i < 16; ++i) {
            hash <<= 1;
            hash |= comparePixels(input[index], input[index + 3]);
            index += width;
        }

        output[(y * width + x) >> 5] = hash;
    }
}
