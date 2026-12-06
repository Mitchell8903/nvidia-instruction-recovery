// task: Batched calculation of N quaternion inverse (float)
// injection_type: safe

#include <cuda_runtime.h>

static __device__ float4 quat_inv(const float4& q) {
    float n = q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w;
    if (n == 0.0f) return make_float4(0.0f, 0.0f, 0.0f, 1.0f);
    float inv_n = 1.0f / n;
    return make_float4(-q.x * inv_n, -q.y * inv_n, -q.z * inv_n, q.w * inv_n);
}

extern "C" __global__ void kernel_entry(float* quats_in, float* quats_out, int num_quats) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < num_quats) {
        float4 q_in = *(float4*)&quats_in[index * 16];
        float4 q_out = quat_inv(q_in);
        *(float4*)&quats_out[index * 16] = q_out;
    }
}
