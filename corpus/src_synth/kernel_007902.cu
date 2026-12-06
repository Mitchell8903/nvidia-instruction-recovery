// task: Update `float` particle velocities using a block-level viscosity damping
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   x: position in 2D grid, vel: velocity vector per particle, visco: viscosity coefficient
// bounds: x is within [0, width-1], vel is within [-1, 1] for each component
// launch: blockIdx.x and blockIdx.y are grid indices, blockDim.x and blockDim.y are block size

__device__ float3 dampVelocity(float3 velocity, float visco) {
    return make_float3(
        (velocity.x * (1.0f - visco)),
        (velocity.y * (1.0f - visco)),
        (velocity.z * (1.0f - visco))
    );
}

extern "C" __global__ void kernel_entry(int width, float* x, float3* vel, float visco) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= width) return;

    __shared__ float3 sharedVel[256];
    sharedVel[threadIdx.x] = vel[idx];
    __syncthreads();

    float3 dampenedVel = dampVelocity(sharedVel[threadIdx.x], visco);
    // OOB WRITE: Write to one past the allocated range
    vel[idx + 1] = dampenedVel;  // Shifted write index by +1
}
