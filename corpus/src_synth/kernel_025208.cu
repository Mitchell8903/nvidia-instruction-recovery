// task: General: Compute Rand index for two sets of int cluster assignments
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   A: first set of cluster assignments (int), B: second set of cluster assignments (int), N: number of elements
// bounds: A and B are both of size N, N > 0
// launch: Grid stride loop with blocks of size at least N

__device__ int shared_mem_size(int N) {
    return ((N + 255) / 256) * 256; // Round up to next multiple of 256 for efficient local memory allocation
}

extern "C" __global__ void kernel_entry(const int* A, const int* B, float* result, int N) {
    extern __shared__ int shared_A[];
    extern __shared__ int shared_B[];

    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < N) {
        shared_A[threadIdx.x] = A[idx];
        shared_B[threadIdx.x] = B[idx];
    }
    
    // Introduce barrier divergence
    if (threadIdx.x % 2 == 0) { __syncthreads(); }

    int TP = 0, TN = 0, FP = 0, FN = 0;

    for (int i = 0; i < N; ++i) {
        if (shared_A[i] == shared_A[threadIdx.x]) {
            if (shared_B[i] == shared_B[threadIdx.x]) {
                TP++;
            } else {
                FP++;
            }
        } else {
            if (shared_B[i] == shared_B[threadIdx.x]) {
                FN++;
            } else {
                TN++;
            }
        }
    }

    __syncthreads();

    int sumTP = 0, sumTN = 0, sumFP = 0, sumFN = 0;
    for (int i = 0; i < blockDim.x; ++i) {
        atomicAdd(&sumTP, shared_A[i] == shared_A[threadIdx.x] && shared_B[i] == shared_B[threadIdx.x]);
        atomicAdd(&sumTN, shared_A[i] != shared_A[threadIdx.x] && shared_B[i] != shared_B[threadIdx.x]);
        atomicAdd(&sumFP, shared_A[i] == shared_A[threadIdx.x] && shared_B[i] != shared_B[threadIdx.x]);
        atomicAdd(&sumFN, shared_A[i] != shared_A[threadIdx.x] && shared_B[i] == shared_B[threadIdx.x]);
    }

    if (idx < N) {
        result[idx] = static_cast<float>(2 * (sumTP + sumTN)) / (2 * (sumTP + sumFP + sumFN));
    }
}
