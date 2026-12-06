// task: Calculate the maximum length of a path in an MCTS tree (int, reduction)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   tree_data: Pointer to array containing the lengths of paths in the MCTS tree.
// bounds: tree_data is a valid pointer with at least 'num_paths' elements.
// launch: 1D grid and block size, with num_paths divisible by blockDim.x.

__device__ int max_reduction(int* data, int n) {
    __shared__ int sdata[256];
    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i < n) {
        sdata[tid] = data[i];
    } else {
        sdata[tid] = 0;
    }
    // __syncthreads(); removed to introduce RAW race

    for (int s = blockDim.x / 2; s > 32; s >>= 1) {
        if (tid < s) {
            sdata[tid] = max(sdata[tid], sdata[tid + s]);
        }
        __syncthreads();
    }

    if (tid < 32) {
        sdata[tid] = max(sdata[tid], sdata[tid + 16]);
        sdata[tid] = max(sdata[tid], sdata[tid + 8]);
        sdata[tid] = max(sdata[tid], sdata[tid + 4]);
        sdata[tid] = max(sdata[tid], sdata[tid + 2]);
        sdata[tid] = max(sdata[tid], sdata[tid + 1]);
    }
    __syncthreads();

    return sdata[0];
}

extern "C" __global__ void kernel_entry(const int* tree_data, int num_paths, int* result) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= num_paths) {
        return;
    }

    result[tid] = max_reduction((int*)&tree_data[tid], 1);
}
