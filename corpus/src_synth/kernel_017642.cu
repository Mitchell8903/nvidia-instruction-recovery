// task: Compute N quaternion products for chaining rotations (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ float4 mul_quat(float4 a, float4 b) {
    return make_float4(
        a.x * b.w + a.y * b.z - a.z * b.y + a.w * b.x,
        -a.x * b.z + a.y * b.w + a.z * b.x + a.w * b.y,
        a.x * b.y - a.y * b.x + a.z * b.w + a.w * b.z,
        a.x * b.x + a.y * b.y + a.z * b.z - a.w * b.w
    );
}

extern "C" __global__ void kernel_entry(float4* q1, float4* result, int N) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= N) return;

    float4 current = q1[index];
    for (int i = 0; i < N - 1; ++i) {
        current = mul_quat(current, q1[(index + 1 + i) % N]);
    }
    result[index] = current; // WAW race: multiple threads write to the same memory address
}
