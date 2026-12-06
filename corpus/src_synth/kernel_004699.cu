// task: Sort `float` array using global memory Radix sort for N=2000000
// injection_type: waw_data_race

// args:   float *input - input data to be sorted
// bounds: N <= 2048
// launch: N/1024 threads, 1024 blocks, shared memory size of at least 4096 bytes

#include <cuda_runtime.h>

__device__ void radixSortSingleDigit(float *input, int digitIndex) {
    __shared__ float shared[4096];
    int tid = threadIdx.x;
    int gid = blockIdx.x * blockDim.x + threadIdx.x;

    if (gid < 2000000) {
        shared[tid] = input[gid];
    }
    __syncthreads();

    for (int offset = 1; offset < blockDim.x; offset *= 2) {
        if (tid >= offset && tid - offset < 4096) {
            float temp = shared[tid - offset];
            shared[tid - offset] = fminf(shared[tid], temp); // WAW race here
            shared[tid] = fmaxf(shared[tid], temp);
        }
        __syncthreads();
    }

    if (gid < 2000000) {
        input[gid] = shared[tid];
    }
}

extern "C" __global__ void kernel_entry(float *input, int N) {
    for (int digitIndex = 0; digitIndex < sizeof(float); ++digitIndex) {
        radixSortSingleDigit(input + blockIdx.x * blockDim.x * sizeof(float), digitIndex);
    }
}
