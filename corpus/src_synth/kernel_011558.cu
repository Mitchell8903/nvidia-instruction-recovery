// task: Reduction for number of inversions in an array (approximate per block)
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ int count_inversions(int a, int b) {
    return (a > b);
}

extern "C" __global__ void kernel_entry(int* arr, int* inversions, int n) {
    extern __shared__ int sdata[];

    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i < n) {
        sdata[tid] = arr[i];
    } else {
        sdata[tid] = 0; // Initialize to avoid reading out-of-bounds
    }

    // Removed __syncthreads() here

    int inv_count = 0;
    for (int j = 0; j < blockDim.x; ++j) {
        inv_count += count_inversions(sdata[tid], sdata[j]);
    }

    inversions[blockIdx.x] = inv_count;
}
