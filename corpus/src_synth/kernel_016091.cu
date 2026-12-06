// task: Calculate 3D column-integrated water path (float).
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   grid_size: the size of the 3D grid
// bounds: grid_size must be positive and divisible by blockDim.x, blockDim.y, blockDim.z
// launch: gridDim * blockDim must match the size of the 3D grid

extern "C" __global__ void kernel_entry(float* input, float* output, int grid_size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= grid_size) return;

    long long z_idx = blockIdx.z * blockDim.z + threadIdx.z;
    if (z_idx >= grid_size) return;

    long long y_idx = blockIdx.y * blockDim.y + threadIdx.y;
    if (y_idx >= grid_size) return;

    float sum = 0.0f;
    for (long long i = z_idx; i < grid_size; ++i) {
        __syncthreads(); // Remove this barrier
        long long offset = idx + i * grid_size * grid_size;
        sum += input[offset];
    }
    output[idx] = sum;
}
