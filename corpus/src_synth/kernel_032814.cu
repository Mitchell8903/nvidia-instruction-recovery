// task: Fused multiply-add for complex numbers (C[i]=A[i]*B[i]+D[i]) (complex<float>, global memory)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   A, B, D, C - pointers to arrays of complex floats
// bounds: all arrays are of equal length
// launch: 1D grid-stride loop

__device__ __forceinline__ float2 mul_add(const float2& a, const float2& b, const float2& d) {
    return make_float2(a.x * b.x - a.y * b.y + d.x,
                      a.x * b.y + a.y * b.x + d.y);
}

extern "C" __global__ void kernel_entry(float2* A, float2* B, float2* D, float2* C) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    int N = gridDim.x * blockDim.x;

    for (; idx < N; idx += N) {
        C[idx] = make_float2(A[idx].x * B[idx].x - A[idx].y * B[idx].y + D[idx].x,
                             A[idx].x * B[idx].y + A[idx].y * B[idx].x + D[idx].y);
    }
}
