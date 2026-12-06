// task: Compute dot product of two sparse vectors (float).
// injection_type: safe

#include <cuda_runtime.h>

// args:   a - float pointer to first vector, b - float pointer to second vector, c - float output pointer, n - int length of vectors, nnz_a - int number of non-zero elements in a, nnz_b - int number of non-zero elements in b
// bounds: n > 0, nnz_a <= n, nnz_b <= n
// launch: grid-stride loop with blockDim.x >= nnz_a and blockDim.y >= nnz_b

extern "C" __global__ void kernel_entry(const float* a, const float* b, float* c, int n, int nnz_a, int nnz_b) {
    extern __shared__ float s_a[];
    extern __shared__ float s_b[];

    int tid = threadIdx.x;
    int gid = blockIdx.x * blockDim.x + threadIdx.x;

    if (tid < nnz_a) {
        s_a[tid] = a[gid];
    } else {
        s_a[tid] = 0.0f;
    }
    __syncthreads();

    if (tid < nnz_b) {
        s_b[tid] = b[gid];
    } else {
        s_b[tid] = 0.0f;
    }
    __syncthreads();

    float sum = 0.0f;
    for (int i = 0; i < n; ++i) {
        sum += s_a[i] * s_b[i];
    }

    if (tid == 0) {
        c[blockIdx.x] = sum;
    }
}
