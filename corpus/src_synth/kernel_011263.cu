// task: Perform SIMD-like float4 vector multiplication (element-wise).
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ float4 mul(float4 a, float4 b) {
    return make_float4(a.x * b.x, a.y * b.y, a.z * b.z, a.w * b.w);
}

extern "C" __global__ void kernel_entry(float4* A, float4* B, float4* C, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < static_cast<long long>(n)) {
        // Removed the synchronization barrier
        C[idx] = mul(A[idx], B[idx]);
        __syncthreads();  // Added here instead
    }
}
