// task: Max reduction of 1D long long array
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   data: Input 1D array of long long integers
// bounds: data is not null, size > 0
// launch: grid size >= (size + blockDim.x - 1) / blockDim.x, block size = [1, 512]

__device__ long long max_reduce(long long a, long long b) {
    return a > b ? a : b;
}

extern "C" __global__ void kernel_entry(long long* data, long long* result, int size) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int gid = blockIdx.x * blockDim.x + threadIdx.x;

    __shared__ long long sdata[512];
    
    if (gid < size) {
        sdata[tid] = data[gid]; // Plain non-atomic write
    } else {
        sdata[tid] = -9223372036854775808LL; // Initialize to LLONG_MIN
    }
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] = max_reduce(sdata[tid], sdata[tid + s]); // Plain non-atomic write
        }
        __syncthreads();
    }

    if (tid == 0) {
        result[bid] = sdata[0];
    }
}
