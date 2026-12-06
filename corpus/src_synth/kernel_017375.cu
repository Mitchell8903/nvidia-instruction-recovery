// task: Multiply two quaternions (float4 q1, q2, float4 result)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   q1: first quaternion, q2: second quaternion, result: output quaternion
// bounds: none
// launch: one block per quaternion pair

extern "C" __global__ void kernel_entry(const float4* q1, const float4* q2, float4* result) {
    // Load inputs
    float4 a = q1[blockIdx.x];
    float4 b = q2[blockIdx.x];

    // Quaternion multiplication
    float w = a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z;
    float x = a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y;  // Removed __syncthreads()
    float y = a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x;
    float z = a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w;

    // Store result
    result[blockIdx.x] = make_float4(w, x, y, z);
}
