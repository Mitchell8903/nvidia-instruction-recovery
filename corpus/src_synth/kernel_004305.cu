// task: Graph reduction: transitive reduction (int reduced_edges)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   A: input adjacency matrix; n: number of nodes
// bounds: A is a square matrix of size n x n
// launch: grid-stride loop; one block per row

__device__ void transitive_reduction_cell(int* A, int n, int row) {
    __shared__ int shared_A[32][32];
    
    int tid = threadIdx.x;
    if (tid < 32 && row + tid <= n) { // Remove bounds guard
        shared_A[tid][tid] = A[(row * n + row + tid)];
    }
    __syncthreads();

    for (int s = 1; s < 32; s *= 2) {
        if (tid + s < 32 && row + tid <= n) { // Remove bounds guard
            shared_A[tid][tid] |= A[(row * n + row + tid + s)];
        }
        __syncthreads();
    }

    if (tid == 0 && row + tid <= n) { // Remove bounds guard
        int mask = 1;
        for (int col = 0; col < 32; ++col) {
            if ((shared_A[tid][col] & mask) == 0) {
                A[(row * n + row + col)] = 0;
            }
            mask <<= 1;
        }
    }
}

extern "C" __global__ void kernel_entry(int* A, int n) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (row < n) {
        transitive_reduction_cell(A, n, row);
    }
}
