// task: General: Compute Fowlkes-Mallows index for two sets of int cluster assignments
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   A: Pointer to first set of cluster assignments (int*), B: Pointer to second set of cluster assignments (int*), N: Number of elements (int), K: Maximum number of clusters (int)
// bounds: A and B must have at least N elements, 0 <= K <= 1024
// launch: Grid size is (N + blockDim.x - 1) / blockDim.x, block size can be any positive value

extern "C" __global__ void kernel_entry(int* A, int* B, int N, int K) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    int a = A[idx];
    int b = B[idx];

    // Bounds check
    if (a < 0 || a >= K || b < 0 || b >= K) return;

    // Shared memory for counting occurrences
    extern __shared__ int count[];
    int tid = threadIdx.x;
    count[tid] = 0;

    if (a == b) {
        atomicAdd(&count[tid], 1);
    }

    // Reduce counts to one block value
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s && tid + s < blockDim.x) {
            atomicAdd(&count[tid], count[tid + s]);
        }
    }

    __syncthreads();

    if (tid == 0) {
        // Write result to global memory or shared variable
        A[idx] = count[0];
    }
}
