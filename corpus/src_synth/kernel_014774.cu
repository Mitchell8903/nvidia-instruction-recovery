// task: Generate uniform float numbers (LCG) into a 3D grid in global memory.
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* output, long long width, long long height, long long depth, int seed) {
    // Compute 3D index
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;
    long long z = blockIdx.z * blockDim.z + threadIdx.z;

    // Bounds check
    if (x >= width || y >= height || z >= depth) {
        return;
    }

    // Linear index
    long long idx = z * width * height + y * width + x;

    // LCG parameters
    const float a = 1664525.0f;
    const float c = 1013904223.0f;
    const float m = 4294967296.0f;

    // Generate uniform float using LCG
    float rand_val = (a * seed + c) / m;
    output[idx] = rand_val;  // Missing __syncthreads() here
}
