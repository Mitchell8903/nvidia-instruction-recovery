// task: Pairwise sequence Hamming distance (int, popcount)
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const int* a, 
    const int* b, 
    int* output, 
    int n) {
    
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int total_threads = blockDim.x * gridDim.x;

    for (int i = tid + bid * blockDim.x; i < n; i += total_threads) {
        if (i >= n) break;
        
        const int distance = __popc(a[i] ^ b[i]);
        output[i] = distance; // Removed __syncthreads()
    }
}
