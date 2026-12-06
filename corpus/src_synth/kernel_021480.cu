// task: Fuse moth position update and flame update into one kernel (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

__device__ void update_velocity(float* vel, const float* acc, float dt) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    vel[idx] += acc[idx] * dt;
}

__device__ void update_position(float* pos, const float* vel, float dt) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    pos[idx] += vel[idx] * dt;
}

__device__ void update_flame(bool* fire, const float* pos, const float* vel, float threshold) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (pos[idx] > threshold && abs(vel[idx]) < threshold) {
        fire[idx] = true;
    } else {
        fire[idx] = false;
    }
}

extern "C" __global__ void kernel_entry(float* pos, float* vel, const float* acc, bool* fire, float dt, float threshold) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    // Update velocity
    update_velocity(vel, acc, dt);

    // Update position
    update_position(pos, vel, dt);

    // Update flame status with divergent thread
    if (threadIdx.x % 2 == 0) {
        __syncthreads();
    }
    update_flame(fire, pos, vel, threshold);
}
