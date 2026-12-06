// task: Encode depth buffer to a texture (float to uint)
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ unsigned int encode_depth(float depth) {
    if (depth <= 0.0f) return 0u;
    if (depth >= 1.0f) return UINT_MAX;
    return static_cast<unsigned int>(depth * UINT_MAX);
}

extern "C" __global__ void kernel_entry(
    const float* __restrict__ depth_buffer,
    unsigned int* __restrict__ texture_buffer,
    long long width,
    long long height
) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    float depth = depth_buffer[y * width + x];
    unsigned int encoded_depth = encode_depth(depth);

    // Remove __syncthreads() to introduce WAR data race
    // texture_buffer[y * width + x] = encoded_depth;
}
