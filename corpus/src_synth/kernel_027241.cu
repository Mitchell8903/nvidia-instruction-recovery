// task: Perform 32x32 Inverse DCT on luminance block (float, global memory)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   luma: pointer to input luminance block of 32x32 floats in global memory
// bounds: none, assumes full 32x32 block is accessible
// launch: grid-stride loop with 1 block of 32 threads

__device__ float icosf(float x) {
    return cos(x * M_PI / 180.0f);
}

extern "C" __global__ void kernel_entry(float* luma) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;

    if (i < 32 && j < 32) {
        float sum = 0.0f;
        for (int k = 0; k < 8; ++k) {
            for (int l = 0; l < 8; ++l) {
                sum += icosf((2 * threadIdx.x + 1) * k * M_PI / 16) *
                       icosf((2 * threadIdx.y + 1) * l * M_PI / 16) *
                       (float)(k == 0 ? 1.0 / sqrt(2.0) : 1.0) *
                       (float)(l == 0 ? 1.0 / sqrt(2.0) : 1.0) *
                       luma[i * 32 + j];
            }
        }
        // WAW race vulnerability: non-atomic write to the same address
        luma[i * 32 + j] = sum;
    }

    __syncthreads();
}
