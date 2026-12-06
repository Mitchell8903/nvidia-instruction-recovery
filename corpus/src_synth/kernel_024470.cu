// task: Bilinear interpolation of a 2D signed distance field (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   sdf: input 2D signed distance field, size is width * height
// bounds: width and height are positive integers
// launch: grid-stride loop with block.x = width and block.y = height

__device__ float bilinear_interpolate(float* sdf, int width, int height, float x, float y) {
    int x0 = __float2int_rz(x);
    int y0 = __float2int_rz(y);
    int x1 = min(x0 + 1, width - 1);
    int y1 = min(y0 + 1, height - 1);

    float tx = x - x0;
    float ty = y - y0;

    float v00 = sdf[y0 * width + x0];
    float v10 = sdf[y0 * width + x1]; // Removed __syncthreads() here
    float v01 = sdf[y1 * width + x0];
    float v11 = sdf[y1 * width + x1];

    return (1.0f - tx) * ((1.0f - ty) * v00 + ty * v01) + tx * ((1.0f - ty) * v10 + ty * v11);
}

extern "C" __global__ void kernel_entry(float* output, float* sdf, int width, int height) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < width * height) {
        float x = idx % width + 0.5f; // Sample at the center of each pixel
        float y = idx / width + 0.5f;
        output[idx] = bilinear_interpolate(sdf, width, height, x, y); // Removed __syncthreads() here
    }
}
