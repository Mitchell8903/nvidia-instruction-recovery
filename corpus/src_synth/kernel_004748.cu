// task: Sort `int` array where input is from pinned host memory (optimized transfer + sort)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   A - input/output array of integers, size N
// bounds: N > 0
// launch: grid size and block size are chosen to minimize latency and maximize throughput

__device__ void swap(int &a, int &b) {
    int temp = a;
    a = b;
    b = temp;
}

extern "C" __global__ void kernel_entry(int *A, int N) {
    const int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= N) return;

    // Perform a simple bubble sort on the thread's segment of the array
    for (int i = 0; i < N - tid; ++i) {
        if (A[tid + i] > A[tid + i + 1]) {
            swap(A[tid + i], A[tid + i + 1]);
        }
    }

    // Introduce a barrier divergence bug
    if (tid % 2 == 0) { __syncthreads(); }  // Only even threads execute the barrier

    // Perform a grid-stride reduction to ensure the whole segment is sorted
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s && tid + s < N - tid) {
            swap(A[tid + s], A[tid]);
        }
        __syncthreads();
    }
}
