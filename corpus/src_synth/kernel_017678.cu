// task: Compute N robot base velocities from wheel encoders (mobile robots) (float)
// injection_type: safe

#include <cuda_runtime.h>

// args:   vel_left: pointer to input left wheel encoder values (float)
//         vel_right: pointer to input right wheel encoder values (float)
//         base_vel: pointer to output robot base velocities (float)
// bounds: N > 0, vel_left and vel_right are of size N
// launch: gridSize = ceil(N / blockDim.x), blockSize = any

__device__ float compute_base_velocity(float left_enc, float right_enc) {
    // Simplified model: average the wheel velocities
    return (left_enc + right_enc) / 2.0f;
}

extern "C" __global__ void kernel_entry(const float* vel_left, const float* vel_right, float* base_vel, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < static_cast<long long>(N)) {
        base_vel[idx] = compute_base_velocity(vel_left[idx], vel_right[idx]);
    }
}
