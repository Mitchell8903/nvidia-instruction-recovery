// task: Sum reduction of 1D long long array
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ void reduce_block(long long* data, int tid) {
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            data[tid] += data[tid + s];
        }
        __syncthreads();
    }
}

extern "C" __global__ void kernel_entry(long long* input, long long* output, int n) {
    int tid = threadIdx.x;
    int gid = blockIdx.x * blockDim.x + threadIdx.x;

    if (gid < n) {
        output[tid] = input[gid];
    }

    reduce_block(output, tid);

    if (tid == 0) {
        output[blockIdx.x] = output[0]; // Out-of-bounds write here
    }
}
