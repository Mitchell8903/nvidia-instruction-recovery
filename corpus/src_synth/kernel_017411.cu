// task: Convert N Euler angle sets to quaternions (float)
// injection_type: safe

#include <cuda_runtime.h>

// args:   euler_angles - input array of N sets of 3 Euler angles (float)
// bounds: N must be divisible by blockDim.x * gridDim.x and each set contains exactly 3 Euler angles
// launch: 1D launch with N/3 threads

__device__ float toRadians(float degrees) {
    return degrees * 3.14159265358979f / 180.0f;
}

extern "C" __global__ void kernel_entry(const float* euler_angles, float* quaternions, int N) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < N / 3) {
        float roll = toRadians(euler_angles[index * 3]);
        float pitch = toRadians(euler_angles[index * 3 + 1]);
        float yaw = toRadians(euler_angles[index * 3 + 2]);

        float cy = cosf(yaw * 0.5f);
        float sy = sinf(yaw * 0.5f);
        float cp = cosf(pitch * 0.5f);
        float sp = sinf(pitch * 0.5f);
        float cr = cosf(roll * 0.5f);
        float sr = sinf(roll * 0.5f);

        quaternions[index * 4] = cr * cp * cy + sr * sp * sy;
        quaternions[index * 4 + 1] = sr * cp * cy - cr * sp * sy;
        quaternions[index * 4 + 2] = cr * sp * cy + sr * cp * sy;
        quaternions[index * 4 + 3] = cr * cp * sy - sr * sp * cy;
    }
}
