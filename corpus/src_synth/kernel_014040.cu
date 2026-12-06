// task: Complex float 1D Dot Product (A*.B)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   A - input vector of complex floats, B - input vector of complex floats, result - output scalar
// bounds: len(A) == len(B)
// launch: gridDim.x * blockDim.x must be greater than or equal to the length of A

__device__ float dotProduct(float4 a, float4 b) {
    return a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
}

extern "C" __global__ void kernel_entry(const float* A, const float* B, float* result, int len) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= len) {
        return;
    }

    // Removed __syncthreads()
    float4 a = *(float4*)&A[idx * 2];
    float4 b = *(float4*)&B[idx * 2];
    *result += dotProduct(a, b);
}
