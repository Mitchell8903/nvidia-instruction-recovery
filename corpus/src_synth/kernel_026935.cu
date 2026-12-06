// task: Embed watermark into Radon transform domain using `float` projections.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   input: float* - Input image data, rows x cols
// bounds: input is at least 1x1, dimensions are even
// launch: grid-stride loop, block size 32x32

__device__ void embed_watermark(float* output, const float* input, int width, int height, float watermark) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        int idx = y * width + x;
        output[idx] = input[idx] + watermark; // Removed __syncthreads() here
    }
}

extern "C" __global__ void kernel_entry(float* output, const float* input, int width, int height, float watermark) {
    embed_watermark(output, input, width, height, watermark);
}
