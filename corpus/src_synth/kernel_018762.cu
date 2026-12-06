// task: Erosion of binary mask using texture object for boundary handling (zero)
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const float *mask_in,
    float *mask_out,
    int width,
    int height) {
    
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    __shared__ float sh_mask[16][16];

    int tx = threadIdx.x;
    int ty = threadIdx.y;

    int gx = x - 7 + tx;
    int gy = y - 7 + ty;

    // Load boundary conditions
    if (gx < 0 || gx >= width) sh_mask[ty][tx] = 0.0f;
    else if (gy < 0 || gy >= height) sh_mask[ty][tx] = 0.0f;
    else sh_mask[ty][tx] = mask_in[gy * width + gx];

    __syncthreads();

    float min_val = sh_mask[ty][tx];
    for (int i = 1; i < 16; ++i) {
        if (ty >= i) min_val = fminf(min_val, sh_mask[ty - i][tx]);
    }

    for (int j = 1; j < 16; ++j) {
        if (tx >= j) min_val = fminf(min_val, sh_mask[ty][tx - j]);
    }

    __syncthreads();

    // WAW data race vulnerability: non-atomic write to the same address
    mask_out[y * width + x] = min_val;
}
