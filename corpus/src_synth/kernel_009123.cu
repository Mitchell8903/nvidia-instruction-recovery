// task: Parallel generation of suffix array (int, specific SA-IS step, large scale)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   sa: output suffix array, text: input text, n: length of text
// bounds: 0 <= sa[i] < n for all i; 1 <= n
// launch: gridDim.x * blockDim.x >= n

extern "C" __global__ void kernel_entry(int* sa, const int* text, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    // Example operation: assign the index to the suffix array
    if (threadIdx.x < 128) { __syncthreads(); }
    sa[idx] = static_cast<int>(idx);
}
