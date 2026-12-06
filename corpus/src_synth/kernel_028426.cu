// task: Compute float dot product of two embedding vectors (res = sum(A[i]*B[i]))
// injection_type: safe

#include <cuda_runtime.h>

// args:   A - pointer to first vector, B - pointer to second vector, N - size of vectors
// bounds: A and B must be at least N elements long
// launch: grid stride loop with N threads per block, blocks = (N + 255) / 256

extern "C" __global__ void kernel_entry(float* A, float* B, int N, float* res) {
    const int tid = threadIdx.x;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= N) return;

    extern __shared__ float sA[];
    sA[tid] = A[idx];
    __syncthreads();

    extern __shared__ float sB[];
    sB[tid] = B[idx];
    __syncthreads();

    float sum = 0.0f;
    for (int i = tid; i < N; i += blockDim.x) {
        sum += sA[i] * sB[i];
    }
    __syncthreads();

    if (tid == 0) {
        res[blockIdx.x] = sum;
    }
}
