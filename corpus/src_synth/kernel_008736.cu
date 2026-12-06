// task: HDR to SDR conversion (float, simple clipping)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   src: input HDR image in float format
// bounds: src is a 2D array with width and height of positive integers
// launch: grid-stride loop with dynamic shared memory for thread safety

__device__ void clip(float &value, float minVal, float maxVal) {
    if (value < minVal) value = minVal;
    else if (value > maxVal) value = maxVal;
}

extern "C" __global__ void kernel_entry(float *src, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        const int idx = y * width + x;
        src[idx] = __shfl_sync(0xFFFFFFFF, src[idx], 1); // Remove the atomic guard
        clip(src[idx], 0.0f, 1.0f);
    }
}
