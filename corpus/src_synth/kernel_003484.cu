// task: Compact active ray lists using block-level cooperative groups (int, cg::exclusive_scan)
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* input, int* output, int n) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    // Initialize shared memory for exclusive scan
    __shared__ int shared_scan[256];
    int tid = threadIdx.x;
    int sh_idx = tid;

    // Load data into shared memory
    if (tid < 256) {
        shared_scan[tid] = idx < n ? input[idx] : 0;
    }
    __syncthreads();

    // Perform exclusive scan in shared memory
    for (int s = 1; s <= sh_idx; s <<= 1) {
        int val = __shfl_down_sync(0xFFFFFFFF, shared_scan[sh_idx - s], s);
        if (tid >= s) shared_scan[sh_idx] += val;
    }

    // Swap read and write to introduce WAR race
    output[idx] = shared_scan[tid];  // Remove __syncthreads() here
}
