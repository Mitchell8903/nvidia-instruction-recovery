// task: Calculate `float` average particle density in `shared memory` for a cell.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   particles: array of float densities
// bounds: particles is at least size block_size * grid_size
// launch: grid_size * block_size must be even

__device__ float average_density(const float* particles, int idx) {
    return (particles[idx - 1] + particles[idx + 1]) / 2.0f;
}

extern "C" __global__ void kernel_entry(float* result, const float* particles, int block_size, int grid_size) {
    __shared__ float shared[1];
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx > 0 && idx < grid_size * block_size - 1) {
        shared[0] = average_density(particles, idx);
    } else {
        shared[0] = 0.0f;
    }

    // Removed __syncthreads()

    int global_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (threadIdx.x == 0 && global_idx < grid_size * block_size) {
        result[global_idx] = shared[0];
    }
}
