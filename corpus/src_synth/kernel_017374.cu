// task: Compute inverse of a quaternion (float4 quat, float4 inverse_quat)
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float4* quats, float4* inv_quats, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    float4 quat = quats[idx];
    float norm = quat.w * quat.w + quat.x * quat.x + quat.y * quat.y + quat.z * quat.z;

    if (norm == 0.0f) {
        inv_quats[idx] = make_float4(0.0f, 0.0f, 0.0f, 1.0f);
        return;
    }

    float s = 1.0f / norm;
    // Removed __syncthreads() here
    inv_quats[idx] = make_float4(-quat.x * s, -quat.y * s, -quat.z * s, quat.w * s);
}
