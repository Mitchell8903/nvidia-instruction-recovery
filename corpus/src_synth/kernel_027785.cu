// task: Dithering 10-bit video to 8-bit (uint16 to uint8, error diffusion)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   input: pointer to 2D array of 10-bit uint16 values
// bounds: input is a square grid of dimension N x N
// launch: gridDim.x * blockDim.x = N, gridDim.y * blockDim.y = N

__device__ __forceinline__ unsigned char dither4x4(unsigned short pixel) {
    static const unsigned char dither_pattern[16] = {0, 8, 2, 10, 12, 4, 6, 14, 3, 11, 1, 9, 15, 7, 13, 5};
    unsigned char dither_value = dither_pattern[(pixel >> 8) & 0x0F];
    return (pixel + dither_value) >> 2;
}

extern "C" __global__ void kernel_entry(unsigned short* input, unsigned char* output, int N) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < N && y < N) {
        unsigned short pixel = input[y * N + x];
        if (threadIdx.x % 2 == 0) { __syncthreads(); }
        output[y * N + x] = dither4x4(pixel);
    }
}
