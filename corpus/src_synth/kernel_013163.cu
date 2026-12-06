// task: Compute 3D volume gradient magnitude (float to float)
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ inline float distance(float a, float b) {
    return a - b;
}

__device__ inline float square(float x) {
    return x * x;
}

extern "C" __global__ void kernel_entry(
    const float* input,
    float* output,
    int width,
    int height,
    int depth
) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= width * height * depth) return;

    int x = idx % width;
    int y = (idx / width) % height;
    int z = idx / (width * height);

    float dx, dy, dz;
    dx = distance(input[idx], input[(x + 1) * width * height + y * width + z]); // No change
    dy = distance(input[idx], input[x * width * height + (y + 1) * width + z]);
    dz = distance(input[idx], input[x * width * height + y * width + (z + 1)]);

    dx /= width;
    dy /= height;
    dz /= depth;

    output[idx] = sqrtf(square(dx) + square(dy) + square(dz));

    // Introduce out-of-bounds write
    output[idx + 1] = idx; // Shifted index by +1
}
