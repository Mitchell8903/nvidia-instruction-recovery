// task: Rotate float3 vertices around an axis with a quaternion
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   vertices: pointer to float3 vertices, count: number of vertices, axis: rotation axis as float3, angle: rotation angle in radians
// bounds: count >= 1, vertices points to valid memory for count elements, axis is a normalized vector
// launch: grid-stride loop with block size (16, 16, 1), threads per vertex

extern "C" __global__ void kernel_entry(float3* vertices, int count, float3 axis, float angle) {
    const int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= count) return;

    // Normalize axis for safety
    float len = axis.x * axis.x + axis.y * axis.y + axis.z * axis.z;
    if (len != 1.0f) {
        float inv_len = 1.0f / sqrtf(len);
        axis.x *= inv_len;
        axis.y *= inv_len;
        axis.z *= inv_len;
    }

    // Convert angle to quaternion components
    float half_angle = angle * 0.5f;
    float sin_half_angle = sinf(half_angle);
    float cos_half_angle = cosf(half_angle);

    float qx = axis.x * sin_half_angle;
    float qy = axis.y * sin_half_angle;
    float qz = axis.z * sin_half_angle;
    float qw = cos_half_angle;

    // Quaternion rotation formula
    float3 v = vertices[tid];
    float x2 = v.x * v.x;
    float y2 = v.y * v.y;
    float z2 = v.z * v.z;
    float xy = v.x * v.y;
    float xz = v.x * v.z;
    float yz = v.y * v.z;

    vertices[tid].x = (1 - 2 * (y2 + z2)) * x2 + (2 * (xz - qy)) * v.x + (2 * (xy + qz)) * v.y + (2 * (qy * v.z - qz * xy)) * v.z;
    vertices[tid].y = (1 - 2 * (x2 + z2)) * y2 + (2 * (xy + qx)) * v.x + (2 * (yz - qw)) * v.y + (2 * (qw * v.z + qz * xy)) * v.z;
    vertices[tid].z = (1 - 2 * (x2 + y2)) * z2 + (2 * (xz + qy)) * v.x + (2 * (yz + qw)) * v.y + (2 * (qw * v.x - qy * v.z)) * v.z;
}
