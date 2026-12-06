// task: Compute the minimum braking distance required for each vehicle (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   velocities: input array of vehicle speeds (m/s)
// bounds: velocities is a non-empty array, gridDim.x * blockDim.x equals the number of vehicles
// launch: 1D launch with at least one block

__device__ float calculate_braking_distance(float velocity) {
    return velocity * velocity / (2.0f * 9.81f);
}

extern "C" __global__ void kernel_entry(const float* velocities, float* distances) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < gridDim.x * blockDim.x) {
        distances[idx] = calculate_braking_distance(velocities[idx]); // Remove __syncthreads() here
    }
}
