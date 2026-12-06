// task: Batched quaternion normalization using `__fdividef` (float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   quats: input batch of quaternions, nquats: number of quaternions
// bounds: quats points to a valid array of 4n floats with nquats > 0
// launch: gridDim.x * blockDim.x >= nquats

__device__ float4 normalize_quat(float4 q) {
    float norm = __fdividef(1.0f, sqrt(q.x*q.x + q.y*q.y + q.z*q.z + q.w*q.w));
    return make_float4(norm * q.x, norm * q.y, norm * q.z, norm * q.w);
}

extern "C" __global__ void kernel_entry(float* quats, int nquats) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= nquats) { // Injection: change '<' to '<='
        float4 q = *(float4*)(quats + 4 * idx); // Injection: remove the bounds check
        float4 normalized_q = normalize_quat(q);
        *(float4*)(quats + 4 * idx) = normalized_q;
    }
}
