// task: Search `int` array for elements that are multiples of `K`
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* arr, int N, int K) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    if (arr[idx] % K == 0) {
        // Introduce barrier divergence
        if (threadIdx.x < 16) { __syncthreads(); }
        arr[idx] = -1; // Example: marking multiples of K with -1
    }
}
