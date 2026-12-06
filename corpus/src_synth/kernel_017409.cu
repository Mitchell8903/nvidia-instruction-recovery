// task: Normalize N quaternions (float)
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ float4 normalize_quaternion(float4 q) {
    float norm = sqrtf(q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w);
    if (norm == 0.0f) {
        return make_float4(0.0f, 0.0f, 0.0f, 1.0f); // Return identity quaternion
    }
    return make_float4(q.x / norm, q.y / norm, q.z / norm, q.w / norm);
}

extern "C" __global__ void kernel_entry(float4* quaternions, int N) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index <= N) { // Introduce out-of-bounds write vulnerability
        quaternions[index] = normalize_quaternion(quaternions[index]);
    }
}
