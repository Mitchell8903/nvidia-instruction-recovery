// task: Graph querying: PageRank rank for all nodes (int rank)
// injection_type: safe

#include <cuda_runtime.h>

// args:   A - adjacency matrix, n - number of nodes, out - output ranks
// bounds: A is a square matrix with dimensions [n][n], out is an array of length n
// launch: at least one block per node

__device__ float max_reduce(float* arr, int n) {
    extern __shared__ float s_data[];
    unsigned int tid = threadIdx.x;
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i < n) s_data[tid] = arr[i];
    else s_data[tid] = -1.0f;
    __syncthreads();

    for (unsigned int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) s_data[tid] = fmax(s_data[tid], s_data[tid + s]);
        __syncthreads();
    }

    return tid == 0 ? s_data[0] : -1.0f;
}

extern "C" __global__ void kernel_entry(int* A, int n, float* out) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= n) return;

    float sum = 0.0f;
    for (int j = 0; j < n; ++j) {
        if (A[idx * n + j] != 0) {
            sum += out[j];
        }
    }

    __shared__ float s_sum[256];
    unsigned int tid = threadIdx.x;

    s_sum[tid] = sum / n;
    __syncthreads();

    for (unsigned int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) s_sum[tid] += s_sum[tid + s];
        __syncthreads();
    }

    if (tid == 0) out[idx] = s_sum[0];
}
