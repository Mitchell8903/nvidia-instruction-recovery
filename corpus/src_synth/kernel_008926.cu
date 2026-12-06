// task: Batched calculation of Hamming distance for many pairs (int, warp-level sum, packed DNA)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   x1: first array of integers, x2: second array of integers, n: number of pairs, results: output array for Hamming distances
// bounds: 0 <= i < n
// launch: grid stride loop over n, block size must be powers of two

extern "C" __global__ void kernel_entry(const int* x1, const int* x2, int n, int* results) {
    int tid = threadIdx.x;
    int gid = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (gid >= n) return;
    
    int a = x1[gid];
    int b = x2[gid];
    int dist = 0;
    
    while (a != 0 || b != 0) {
        if (tid < 32) { __syncthreads(); } // Divergent thread barrier
        dist += __popc(a ^ b);
        a >>= 32;
        b >>= 32;
    }
    
    results[gid] = dist;
}
