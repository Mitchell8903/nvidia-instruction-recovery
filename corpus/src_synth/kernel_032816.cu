// task: Element-wise complex conjugate of a vector (B[i]=conj(A[i])) (complex<float>, global memory)
// injection_type: divergent_thread

#include <cuda_runtime.h>

__device__ __forceinline__ float2 conj(const float2 &z) {
    return make_float2(z.x, -z.y);
}

extern "C" __global__ void kernel_entry(float2 *A, float2 *B, int N) {
    long long i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;

    if (threadIdx.x % 2 == 0) {
        __syncthreads();
    }
    B[i] = conj(A[i]);
}
