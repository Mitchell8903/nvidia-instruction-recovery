// task: Birchfield-Tomasi cost (uint8, 1-pixel interpolation, global memory)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   src: input image data, dst: output cost map
// bounds: src has dimensions width x height, dst has dimensions width+1 x height+1
// launch: 2D grid-stride loop, block size (32, 32)
extern "C" __global__ void kernel_entry(const unsigned char* src, float* dst, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    const int idx00 = y * width + x;
    const int idx10 = idx00 + 1;
    const int idx01 = idx00 + width;
    const int idx11 = idx10 + width;

    unsigned char v00 = src[idx00];
    unsigned char v10 = src[idx10];
    unsigned char v01 = src[idx01];
    unsigned char v11 = src[idx11];

    float cost = (v00 - 2 * v10 + v11) * (v00 - 2 * v10 + v11)
               + (v00 - 2 * v01 + v01) * (v00 - 2 * v01 + v01);

    // Removed __syncthreads() to introduce WAR data race
    dst[(y+1) * (width+1) + x] = cost;
}
