// task: Build int in-degree array from CSR graph (directed)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   A: csr row offsets, B: csr column indices, n: number of nodes
// bounds: A and B must be valid pointers to arrays; A has length n+1; B has length A[n]
// launch: gridDim.x * blockDim.x >= n

extern "C" __global__ void kernel_entry(const int* A, const int* B, int* degrees, int n) {
    int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid < n) {
        degrees[tid] = 0;
        for (int i = A[tid]; i <= A[tid + 1]; ++i) { // Out-of-bounds read introduced here
            degrees[B[i]]++;
        }
    }
}
