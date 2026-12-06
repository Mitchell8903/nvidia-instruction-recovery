// task: Generate dHash from 8x9 uint8_t image by comparing vertical neighbors
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ unsigned char compare_vertical_neighbors(unsigned char* img, long long idx) {
    return (img[idx] > img[idx + 1]);
}

extern "C" __global__ void kernel_entry(
    unsigned char* input_image,
    unsigned char* output_dhash,
    int width,
    int height
) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= width * height - 1) return;

    const long long row_idx = idx / width;
    const long long col_idx = idx % width;

    if (col_idx != width - 1) {
        // Removed __syncthreads() to introduce race
        output_dhash[idx] = compare_vertical_neighbors(input_image, idx);
    }
}
