// task: Intersection of two sets of int values (key-value pairs) based on keys.
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* A, int* B, int N) {
    const long long key = (blockIdx.x * blockDim.x + threadIdx.x) * 2;
    if (key >= N * 2) return;

    __shared__ int shared_B[512];
    int idx = threadIdx.x;
    while (idx < N * 2) {
        shared_B[idx] = B[idx];
        idx += blockDim.x;
    }
    __syncthreads();

    if (key >= N * 2) return;

    const int a_key = A[key];
    if (threadIdx.x == 0) { // Introduce barrier divergence
        __syncthreads();
    }

    for (int i = 0; i < N * 2; i += 2) {
        if (shared_B[i] == a_key) {
            A[N * 2 + blockIdx.x * blockDim.x + threadIdx.x] = shared_B[i + 1];
            break;
        }
    }
}
