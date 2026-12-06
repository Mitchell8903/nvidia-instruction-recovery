// task: Generate random numbers for volumetric rendering (uint seed, float phase_function_g, float output).
// injection_type: safe

#include <cuda_runtime.h>

__device__ float fast_inverse_sqrt(float number) {
    float x2, y;
    const float threehalfs = 1.5F;

    x2 = number * 0.5F;
    y = number;
    // Newton's method for square root approximation
    y = (y + threehalfs) / (2.0F * x2);
    return y;
}

__device__ float random_float(uint* seed, uint phase) {
    *seed = (*seed * 1664525U + 1013904223U) + phase;
    return (*seed & 0x7FFFFFFFU) * (1.0F / 2147483648.0F);
}

__device__ void generate_random_numbers(uint seed, float phase_function_g, float* output, int width, int height, int depth) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    int z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x >= width || y >= height || z >= depth) return;

    uint local_seed = seed + __mul24(x, height * depth) + __mul24(y, depth) + z;
    float random_value = random_float(&local_seed, phase_function_g);

    output[__mul24(x, height * depth) + __mul24(y, depth) + z] = random_value;
}

extern "C" __global__ void kernel_entry(uint seed, float phase_function_g, float* output, int width, int height, int depth) {
    generate_random_numbers(seed, phase_function_g, output, width, height, depth);
}
