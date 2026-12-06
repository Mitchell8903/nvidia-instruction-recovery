// task: Perform fixed-point 8x8 IDCT with 12-bit input/output precision (int)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   input: 12-bit fixed-point input data (8x8 block)
// bounds: input must be a pointer to an array of at least 64 elements
// launch: gridDim.x * blockDim.x >= 8, gridDim.y * blockDim.y >= 8

__device__ int idct(int a, int b, int c, int d) {
    int s1 = (a + b) >> 1;
    int s2 = (c + d) >> 1;
    int s3 = (a - b);
    int s4 = (c - d);
    return ((s1 * 9685 + s2 * 17043 + s3 * 28534 + s4 * 41808) >> 15) & 4095;
}

extern "C" __global__ void kernel_entry(int* input, int* output) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx >= 64) return;

    int x = idx % 8;
    int y = idx / 8;

    int idct0 = idct(input[8*y + 0], input[8*y + 2], input[8*y + 4], input[8*y + 6]);
    int idct1 = idct(input[8*y + 1], input[8*y + 3], input[8*y + 5], input[8*y + 7]);

    if (x < 4) {
        __syncthreads();
    }

    output[8*y + 0] = (idct0 + idct1) >> 2;
    output[8*y + 1] = (idct0 - idct1) >> 2;

    int idct2 = idct(input[8*(y+1) + 0], input[8*(y+1) + 2], input[8*(y+1) + 4], input[8*(y+1) + 6]);
    int idct3 = idct(input[8*(y+1) + 1], input[8*(y+1) + 3], input[8*(y+1) + 5], input[8*(y+1) + 7]);

    output[8*y + 2] = (idct2 + idct3) >> 2;
    output[8*y + 3] = (idct2 - idct3) >> 2;

    int idct4 = idct(input[8*(y+2) + 0], input[8*(y+2) + 2], input[8*(y+2) + 4], input[8*(y+2) + 6]);
    int idct5 = idct(input[8*(y+2) + 1], input[8*(y+2) + 3], input[8*(y+2) + 5], input[8*(y+2) + 7]);

    output[8*y + 4] = (idct4 + idct5) >> 2;
    output[8*y + 5] = (idct4 - idct5) >> 2;

    int idct6 = idct(input[8*(y+3) + 0], input[8*(y+3) + 2], input[8*(y+3) + 4], input[8*(y+3) + 6]);
    int idct7 = idct(input[8*(y+3) + 1], input[8*(y+3) + 3], input[8*(y+3) + 5], input[8*(y+3) + 7]);

    output[8*y + 6] = (idct6 + idct7) >> 2;
    output[8*y + 7] = (idct6 - idct7) >> 2;
}
