// task: Update vehicle states using a warp-level reduction for collective braking (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   vel:       float* - velocities of vehicles
//         acc_brake: float - deceleration due to brake
// bounds: vel array length is a multiple of blockDim.x
// launch: gridDim.x * blockDim.x equals the number of vehicles

__device__ void warp_reduce(float& value, int stride) {
    for (int offset = stride / 2; offset > 0; offset /= 2) {
        __syncthreads();
        if (threadIdx.x < offset) {
            value += __shfl_down_sync(0xFFFFFFFF, value, offset);
        }
    }
}

extern "C" __global__ void kernel_entry(float* vel, float acc_brake) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    float my_vel = vel[idx];

    warp_reduce(my_vel, blockDim.x);

    // WAW race introduced here
    vel[idx] = max(0.0f, my_vel + acc_brake);
}
