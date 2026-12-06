// task: Hermitian transpose out-of-place (B=A^H) complex<float>
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ __forceinline__ float2 hermitian_conjugate(float2 a) {
    return make_float2(a.x, -a.y);
}

extern "C" __global__ void kernel_entry(const float2* A, float2* B, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        B[idx] = hermitian_conjugate(A[N - 1 - idx]); // Removed if check
    }
}
