// task: Compute path cost based on maximum joint velocity (float).
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   float* velocities - pointer to input array of joint velocities
// bounds: velocities is not null, gridDim.x * blockDim.x >= number of elements in velocities
// launch: 1D launch with gridDim.x * blockDim.x equal to the number of elements in velocities

__device__ float max_velocity(float v1, float v2) {
    return (v1 > v2) ? v1 : v2;
}

extern "C" __global__ void kernel_entry(float* velocities, float* path_costs, int num_joints) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_joints) {
        float velocity = velocities[idx];
        // Injected WAW data race here
        path_costs[idx] = max_velocity(velocity, 0.5f); // Removed atomicAdd and replaced with plain non-atomic write
    }
}
