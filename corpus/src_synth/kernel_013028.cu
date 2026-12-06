// task: Dot product of float4 vectors using `dp4a` intrinsics
// injection_type: safe

#include <cuda_runtime.h>

__device__ float dot_product(float4 a, float4 b) {
    return __dp4a(a.x, b.x, 0) + __dp4a(a.y, b.y, 0) + __dp4a(a.z, b.z, 0) + __dp4a(a.w, b.w, 0);
}

extern "C" __global__ void kernel_entry(float* A, float* B, float* C, int n) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        float4 a = *(float4*)(A + 4 * idx);
        float4 b = *(float4*)(B + 4 * idx);
        C[idx] = dot_product(a, b);
    }
}
