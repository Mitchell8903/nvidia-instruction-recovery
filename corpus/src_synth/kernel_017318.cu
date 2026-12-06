// task: Transform a vector by a quaternion (float3 vector, float4 quat, in-place update)
// injection_type: safe

#include <cuda_runtime.h>

// args:   v - input/output vector, q - quaternion
// bounds: none
// launch: grid-stride loop, varying block sizes

extern "C" __global__ void kernel_entry(float3* v, float4* q) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= 0 && idx < (long long)v->x * v->y * v->z) {
        float4 quaternion = q[idx];
        float3 vector = v[idx];

        // Quaternion multiplication for rotation
        float4 temp1 = make_float4(
            -quaternion.y * vector.x - quaternion.z * vector.y - quaternion.w * vector.z,
             quaternion.x * vector.x + quaternion.w * vector.y - quaternion.z * vector.z,
            -quaternion.x * vector.y + quaternion.w * vector.x + quaternion.y * vector.z,
            -quaternion.x * vector.z - quaternion.y * vector.y + quaternion.z * vector.x
        );

        float4 temp2 = make_float4(
            quaternion.x * quaternion.y * 2.0f + quaternion.z * quaternion.w * 2.0f,
            quaternion.x * quaternion.z * 2.0f - quaternion.y * quaternion.w * 2.0f,
            quaternion.x * quaternion.w * 2.0f + quaternion.y * quaternion.z * 2.0f,
            quaternion.x * quaternion.x * 2.0f - quaternion.y * quaternion.y * 2.0f -
        quaternion.z * quaternion.z * 2.0f + quaternion.w * quaternion.w * 2.0f
        );

        v[idx] = make_float3(temp1.x + temp2.x, temp1.y + temp2.y, temp1.z + temp2.z);
    }
}
