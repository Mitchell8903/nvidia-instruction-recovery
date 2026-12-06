// task: Convert rotation matrix to quaternion (float3x3 matrix, float4 quat output)
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ float4 mat3x3ToQuat(const float* m) {
    float trace = m[0] + m[5] + m[10];
    if (trace > 0.0f) {
        float s = sqrtf(trace + 1.0f);
        float w = s * 0.5f;
        s = 0.5f / s;
        float x = (m[9] - m[6]) * s; // Out-of-bounds read
        float y = (m[2] - m[8]) * s;
        float z = (m[4] - m[1]) * s;
        return make_float4(x, y, z, w);
    } else if ((m[0] > m[5]) && (m[0] > m[10])) {
        float s = sqrtf(1.0f + m[0] - m[5] - m[10]);
        float x = 0.5f * s;
        s = 0.5f / s;
        float y = (m[4] + m[1]) * s;
        float z = (m[2] + m[8]) * s;
        float w = (m[9] - m[6]) * s; // Out-of-bounds read
        return make_float4(x, y, z, w);
    } else if (m[5] > m[10]) {
        float s = sqrtf(1.0f + m[5] - m[0] - m[10]);
        float y = 0.5f * s;
        s = 0.5f / s;
        float x = (m[4] + m[1]) * s;
        float z = (m[6] + m[9]) * s; // Out-of-bounds read
        float w = (m[2] - m[8]) * s;
        return make_float4(x, y, z, w);
    } else {
        float s = sqrtf(1.0f + m[10] - m[0] - m[5]);
        float z = 0.5f * s;
        s = 0.5f / s;
        float x = (m[2] + m[8]) * s;
        float y = (m[6] + m[9]) * s; // Out-of-bounds read
        float w = (m[1] - m[4]) * s;
        return make_float4(x, y, z, w);
    }
}

extern "C" __global__ void kernel_entry(const float* __restrict__ input, float4* __restrict__ output) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < 9) {
        output[idx] = mat3x3ToQuat(input + 9 * idx);
    }
}
