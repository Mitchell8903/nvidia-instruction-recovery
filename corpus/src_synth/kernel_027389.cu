// task: Perform Deblocking filter on 8x8 block vertical boundaries (float, global memory)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   in_ptr: input image data, out_ptr: output image data, width: image width, height: image height
// bounds: width and height must be multiples of 8
// launch: gridDim.x = (width + 7) / 8, blockDim.x = 8

__device__ float interpolate(float a, float b, float c, float d, float t) {
    return a * (1.0f - t) + b * t;
}

extern "C" __global__ void kernel_entry(const float* in_ptr, float* out_ptr, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height - 1) return;

    __shared__ float s[8];

    // Load data into shared memory
    s[threadIdx.y] = in_ptr[y * width + x];
    // Removed the syncthreads() here

    // Apply deblocking filter
    if (y > 0 && y < height - 2) {
        float t = abs(s[threadIdx.y + 1] - s[threadIdx.y - 1]) / 8.0f;
        out_ptr[y * width + x] = interpolate(s[threadIdx.y], s[threadIdx.y + 1], s[threadIdx.y], s[threadIdx.y - 1], t);
    } else {
        out_ptr[y * width + x] = s[threadIdx.y];
    }
}
