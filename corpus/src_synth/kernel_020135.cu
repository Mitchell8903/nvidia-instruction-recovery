// task: Compute local density from neighbor count (float, inverse volume)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   counts: [input] int* - array of neighbor counts for each point
// bounds: counts is allocated with size equal to num_points
// launch: num_blocks * blockDim.x >= num_points

__device__ float calculate_local_density(int count) {
    return 1.0f / (count + 1); // simple inverse volume calculation, assuming unit volume for simplicity
}

extern "C" __global__ void kernel_entry(const int* counts, float* densities, int num_points) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < num_points) {
        densities[index] = calculate_local_density(counts[index]);
    }
}
