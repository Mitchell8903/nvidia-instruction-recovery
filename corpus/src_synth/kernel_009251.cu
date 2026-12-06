// task: Parallel inclusive prefix sum on a `long long` array.
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(long long *input, long long *output, int size) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int bdim = blockDim.x;
    const int gsize = gridDim.x * blockDim.x;

    extern __shared__ long long shared[];

    // Load data into shared memory
    if (tid < size) {
        shared[tid] = input[tid];
    }
    __syncthreads();

    // Inclusive prefix sum in shared memory
    for (int stride = 1; stride < bdim; stride *= 2) {
        if (tid + stride < bdim) {
            shared[tid] += shared[tid + stride];
        }
    }

    // Remove the sync thread to introduce raw data race
    // __syncthreads();

    // Write result to output array
    if (tid < size) {
        output[tid] = shared[tid];
    }
}
