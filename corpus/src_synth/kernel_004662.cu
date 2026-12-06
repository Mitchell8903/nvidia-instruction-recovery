// task: Sort `int` array descending using Bitonic sort (N=2048, global memory)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   array - input/output array of int, n - size of the array
// bounds: n must be a power of 2, 0 <= i < n for all elements
// launch: gridDim.x * blockDim.x = n

extern "C" __global__ void kernel_entry(int* array, int n) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    // Bitonic sort up
    for (int s = 2; s <= n; s <<= 1) {
        const int i = idx ^ (s / 2);
        if (i > idx && (idx & s) == 0) {
            if ((array[idx] < array[i]) != (idx & 1)) {
                int t = array[idx];
                array[idx] = array[i];
                array[i] = t;
            }
        }
    }

    // Bitonic sort down
    for (int s = n; s > 1; s >>= 1) {
        const int i = idx ^ (s / 2);
        if (i > idx && (idx & s) == 0) {
            if ((array[idx] < array[i]) != (idx & 1)) {
                int t = array[idx];
                array[idx] = array[i];
                array[i] = t;
            }
        }
    }

    // Introduce barrier divergence
    if (threadIdx.x % 2 == 0) { __syncthreads(); }  // Only even threads reach the barrier
}
