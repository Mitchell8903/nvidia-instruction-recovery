// task: MLEM update, float, with system matrix calculated on-the-fly per ray
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   in_data: input data (float), out_data: output data (float), weights: weights (float), system_matrix: system matrix (float)
// bounds: gridIdx.x is the ray index, blockDim.x is the number of threads per block
// launch: One thread per ray

__device__ float calculate_system_matrix(float x, float y) {
    // Example system matrix calculation
    return x * x + y * y;
}

extern "C" __global__ void kernel_entry(float* in_data, float* out_data, float* weights, int width, int height) {
    int ray_idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (ray_idx >= width * height) return;

    int x = ray_idx % width;
    int y = ray_idx / width;

    long long index = static_cast<long long>(y) * width + x;

    float system_matrix_value = calculate_system_matrix(x, y);

    __shared__ float shared_weights[256];
    shared_weights[threadIdx.x] = weights[index];

    __syncthreads();

    out_data[index] = in_data[index] + system_matrix_value * (threadIdx.x % 2 ? 1.0f : -1.0f); // WAW race injection
}
