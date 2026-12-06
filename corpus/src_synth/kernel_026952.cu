// task: Fuse 8x8 DCT and `float` watermark extraction from middle frequencies.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   in_dct: input DCT coefficients, watermark: output watermark data
// bounds: in_dct is a 2D array of size (8,8), watermark is a pointer to float
// launch: grid-stride loop over the 8x8 block

extern "C" __global__ void kernel_entry(float* in_dct, float* watermark) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    // Bounds check for global memory access
    if (x >= 8 || y >= 8) return;

    // Extract middle frequencies (3rd and 4th rows, 3rd and 4th columns)
    float val1 = in_dct[(y + 2) * 8 + x];
    float val2 = in_dct[(y + 3) * 8 + x];
    float val3 = in_dct[y * 8 + (x + 2)];
    float val4 = in_dct[y * 8 + (x + 3)];

    // Move the synchronization barrier here to introduce a RAW race
    __syncthreads();

    // Average the middle frequency values to form the watermark
    *watermark = (val1 + val2 + val3 + val4) / 4.0f;
}
