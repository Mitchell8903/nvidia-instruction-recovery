// task: De-interleave stereo `float` samples (L[i] = C[2*i], R[i] = C[2*i+1])
// injection_type: divergent_thread

#include <cuda_runtime.h>

__device__ void deinterleave(float* L, float* R, const float* C, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n / 2) return;

    if (threadIdx.x % 2 == 0) { __syncthreads(); }
    L[idx] = C[2 * idx];
    R[idx] = C[2 * idx + 1];
}

extern "C" __global__ void kernel_entry(float* L, float* R, const float* C, int n) {
    deinterleave(L, R, C, n);
}
