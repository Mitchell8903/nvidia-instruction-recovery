// task: Convert Euler angles to quaternion (float3 Euler_angles, float4 quaternion)
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ float deg2rad(float degrees) {
    return degrees * 3.141592653589793f / 180.0f;
}

__device__ float4 euler_to_quaternion(float3 Euler_angles) {
    float cos_x = cosf(deg2rad(Euler_angles.x));
    float sin_x = sinf(deg2rad(Euler_angles.x));
    float cos_y = cosf(deg2rad(Euler_angles.y));
    float sin_y = sinf(deg2rad(Euler_angles.y));
    float cos_z = cosf(deg2rad(Euler_angles.z));
    float sin_z = sinf(deg2rad(Euler_angles.z));

    float w = cos_x * cos_y * cos_z - sin_x * sin_y * sin_z;
    float x = sin_x * cos_y * cos_z + cos_x * sin_y * sin_z;
    float y = cos_x * sin_y * cos_z - sin_x * cos_y * sin_z;
    float z = cos_x * cos_y * sin_z + sin_x * sin_y * cos_z;

    return make_float4(w, x, y, z);
}

extern "C" __global__ void kernel_entry(float3* Euler_angles, float4* quaternions, int count) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(count)) return;

    float4 q = euler_to_quaternion(Euler_angles[idx]); // Move the read before the write
    quaternions[idx] = q; // Original write phase
}
