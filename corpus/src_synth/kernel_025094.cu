// task: GMM-EM: Accumulate partial sums for float mean updates in shared memory
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   data - input float array, n - number of elements
// bounds: n >= 0
// launch: grid stride loop with block size (Bx, 1, 1)

__device__ __forceinline__ void accumulate_sum(float* __restrict__ partial_sums, float value) {
    extern __shared__ float sh_data[];
    int tid = threadIdx.x;
    sh_data[tid] = value;
    __syncthreads();
    
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sh_data[tid] += sh_data[tid + s];
        }
        __syncthreads();
    }
    if (tid == 0) {
        partial_sums[blockIdx.x] = sh_data[0];
    }
}

extern "C" __global__ void kernel_entry(float* data, float* partial_sums, int n) {
    int tid = threadIdx.x;
    int bid = blockIdx.x;
    int global_idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (global_idx < n) {
        accumulate_sum(partial_sums, data[global_idx]); // Out-of-bounds read: data[n]
    }
}
