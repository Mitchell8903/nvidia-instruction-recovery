// task: Depth compositing for layered images (front-to-back) (float, float4)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   depth0: input image 1 depth values
//         rgba0:  input image 1 RGBA values
//         depth1: input image 2 depth values
//         rgba1:  input image 2 RGBA values
//         output: output image RGBA values
// bounds: width and height must be multiples of block size
// launch: (width+blockSize-1)/blockSize, (height+blockSize-1)/blockSize, 1

__device__ float4 composite(float depth0, float4 rgba0, float depth1, float4 rgba1) {
    if (depth0 < depth1) {
        return rgba0;
    } else {
        return rgba1;
    }
}

extern "C" __global__ void kernel_entry(
    const float* depth0,
    const float4* rgba0,
    const float* depth1,
    const float4* rgba1,
    float4* output,
    int width,
    int height
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    long long idx = y * static_cast<long long>(width) + x;

    float4 result = composite(depth0[idx], rgba0[idx], depth1[idx], rgba1[idx]);
    output[idx] = result;  // Removed __syncthreads() here
}
