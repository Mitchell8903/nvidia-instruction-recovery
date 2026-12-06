// task: Triangle counting with `atomicCAS` for concurrent updates (int count)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   A - input adjacency matrix (row-major), n - number of vertices
// bounds: A is square, n > 0, A[i][j] is either 0 or 1 for i != j
// launch: blockIdx.x and threadIdx.x are valid indices into the adjacency matrix

__device__ int atomic_add(int* address, int val) {
    return atomicCAS(address, *address, *address + val);
}

extern "C" __global__ void kernel_entry(int* A, long long n, int* count) {
    const long long row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= n) return;

    int sum = 0;
    for (long long col = 0; col < n; ++col) {
        if (A[row * n + col]) {
            sum += atomic_add(&count[0], 1);
        }
    }

    if (threadIdx.x % 2 == 0) __syncthreads();
}
