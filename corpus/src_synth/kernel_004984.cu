// task: Find minimum `int` value and its index
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ void min_reduction(int* input, int n, int* min_val, int* min_idx) {
    extern __shared__ int s_data[];

    int tid = threadIdx.x;
    s_data[tid] = input[tid]; // OOB READ: Change to s_data[tid + 1]
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            if (s_data[tid] > s_data[tid + s]) {
                s_data[tid] = s_data[tid + s];
            }
        }
        __syncthreads();
    }

    *min_val = s_data[0];
    __shared__ int min_idx_shared;
    if (tid == 0) {
        min_idx_shared = 0;
    }
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s && s_data[tid] == s_data[tid + s]) {
            int idx = input[tid + s];
            if (idx < min_idx_shared || (idx == min_idx_shared && tid > threadIdx.x)) {
                min_idx_shared = idx;
            }
        }
        __syncthreads();
    }

    *min_idx = min_idx_shared;
}

extern "C" __global__ void kernel_entry(int* input, int n, int* min_val, int* min_idx) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int bdim = blockDim.x;

    if (tid < n) {
        min_reduction(input + bid * bdim, bdim, min_val, min_idx);
    }
}
