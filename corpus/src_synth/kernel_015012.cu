// task: Remove duplicate hits from detector raw data (int)
// injection_type: raw_data_race

#include <cuda_runtime.h>

#define MAX_HITS 1024

__device__ int hit_distance(int a, int b) {
    return abs(a - b);
}

extern "C" __global__ void kernel_entry(int* input, int* output, int n) {
    extern __shared__ int shared_hits[];

    int tid = threadIdx.x;
    int gid = blockIdx.x * blockDim.x + threadIdx.x;

    if (gid >= n) return;

    shared_hits[tid] = input[gid];
    // Removed __syncthreads() here

    for (int i = 1; i < blockDim.x; ++i) {
        if (tid >= i && hit_distance(shared_hits[tid], shared_hits[tid - i]) == 0) {
            shared_hits[tid] = INT_MAX;
            break;
        }
    }

    output[gid] = shared_hits[tid];
}
