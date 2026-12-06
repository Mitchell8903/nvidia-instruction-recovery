// task: Apply inverse tone mapping to HDR frame (float input)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   input: float pointer to input image, output: float pointer to output image, width: int width of image, height: int height of image
// bounds: 0 <= x < width, 0 <= y < height
// launch: grid-stride loop over pixels

__device__ float inverseToneMapping(float linear) {
    return expf(-linear);
}

extern "C" __global__ void kernel_entry(float* input, float* output, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    int idx = y * width + x;
    if (threadIdx.x % 2 == 0) { __syncthreads(); }
    output[idx] = inverseToneMapping(input[idx]);
}
