// task: Extract `int` watermark from 8x8 DCT coefficients using a shared memory lookup.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   dct_coeffs: pointer to input 8x8 DCT coefficients, watermarks: pointer to output 1D array of watermarks
// bounds: dct_coeffs is aligned to 64 bytes, each element is 4 bytes, watermarks is allocated for at least 16 elements
// launch: gridDim.x * blockDim.x must be at least 8 * 8

extern "C" __global__ void kernel_entry(float* dct_coeffs, float* watermarks) {
    const int tile_size = 8;
    __shared__ float shared_dct[32];

    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < tile_size && col < tile_size) {
        int index = row * tile_size + col;
        shared_dct[threadIdx.y * tile_size + threadIdx.x] = dct_coeffs[index];
    }

    __syncthreads();

    float watermark = 0.0f; // Removed the conditional guard
    for (int i = 0; i < tile_size; ++i) {
        watermark += shared_dct[i];
    }
    watermarks[blockIdx.x * blockDim.x / tile_size] = watermark;
}
