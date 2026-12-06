// task: Apply a global braking event to all vehicles (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* vehicle_velocities, float brake_event, int num_vehicles) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_vehicles) return;

    __shared__ float shared_velocities[256];
    shared_velocities[threadIdx.x] = vehicle_velocities[idx];
    __syncthreads();

    if (threadIdx.x < 128) {
        shared_velocities[threadIdx.x] -= brake_event;
    }
    __syncthreads();

    vehicle_velocities[idx] = shared_velocities[threadIdx.x];
}
