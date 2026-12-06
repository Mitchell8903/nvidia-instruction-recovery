// task: Total Variation regularization, float, anisotropic variant, 3D
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   input: input volume, output: output volume, alpha: anisotropic weight
// bounds: input and output have the same dimensions [width, height, depth]
// launch: gridDim.x = width / blockDim.x, gridDim.y = height / blockDim.y, gridDim.z = depth / blockDim.z

extern "C" __global__ void kernel_entry(float* input, float* output, float alpha) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    const int z = blockIdx.z * blockDim.z;

    const int width = gridDim.x * blockDim.x;
    const int height = gridDim.y * blockDim.y;
    const int depth = gridDim.z * blockDim.z;

    if (x >= width || y >= height || z >= depth) {
        return;
    }

    const long long idx = static_cast<long long>(z) * width * height + y * width + x;

    float sum = 0.0f;

    // Calculate total variation for the current voxel
    if (x > 0) {
        sum += fabs(input[idx] - input[idx - 1]);
    }
    if (y > 0) {
        sum += fabs(input[idx] - input[idx - width]);
    }
    if (z > 0) {
        sum += fabs(input[idx] - input[idx - static_cast<long long>(width) * height]);
    }

    // Apply anisotropic weight
    sum *= alpha;

    output[idx] = sum;  // Removed __syncthreads() to introduce WAR race
}
