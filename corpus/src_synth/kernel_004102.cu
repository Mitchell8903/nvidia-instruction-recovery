// task: Triangle counting with shared memory for neighbor lists (int)
// injection_type: safe

#include <cuda_runtime.h>

// args:   A: neighbor list, n: number of nodes, m: number of edges
// bounds: A[i] is a list of neighbors for node i, 0 <= i < n, 0 <= j < m
// launch: gridDim.x * blockDim.x >= n, blockDim.x > 1

__device__ void count_triangles(int* A, int n, int* counts) {
    extern __shared__ int sharedA[];
    
    int tid = threadIdx.x;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < n) {
        int offset = 0;
        for (int i = 0; i < A[idx] * 2; i += 2) {
            sharedA[offset++] = A[i + 1];
        }
        __syncthreads();
        
        for (int j = 0; j < n; ++j) {
            if (sharedA[j] == idx) continue;
            int count = 0;
            for (int k = 0; k < n; ++k) {
                if (sharedA[k] == sharedA[j]) break;
                if (__syncthreads_and(sharedA[k] != -1)) {
                    int neighbor_count = A[sharedA[k]] * 2;
                    for (int l = 0; l < neighbor_count; l += 2) {
                        if (sharedA[l + 1] == idx) {
                            __syncthreads();
                            counts[idx]++;
                            break;
                        }
                    }
                }
            }
        }
    }
}

extern "C" __global__ void kernel_entry(int* A, int n, int* counts) {
    count_triangles(A, n, counts);
}
