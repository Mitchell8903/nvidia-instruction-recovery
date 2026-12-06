// task: Convert N Euler angle sets (ZYX) to quaternions (float)
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* quaternions, const float* euler_angles, int num_sets) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_sets) return;

    const float& yaw = euler_angles[idx * 3];
    const float& pitch = euler_angles[idx * 3 + 1];
    const float& roll = euler_angles[idx * 3 + 2];

    float cy = cos(yaw * 0.5f);
    float sy = sin(yaw * 0.5f);
    float cp = cos(pitch * 0.5f);
    float sp = sin(pitch * 0.5f);
    float cr = cos(roll * 0.5f);
    float sr = sin(roll * 0.5f);

    quaternions[idx * 4] = cr * cp * cy + sr * sp * sy;
    quaternions[idx * 4 + 1] = sr * cp * cy - cr * sp * sy;
    quaternions[idx * 4 + 2] = cr * sp * cy + sr * cp * sy;
    quaternions[idx * 4 + 3] = cr * cp * sy - sr * sp * cy; // OOB WRITE: idx * 4 + 3
}
