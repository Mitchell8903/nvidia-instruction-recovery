// task: Compact neighbor list using stream compaction (int)
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* input, char* mask, int* output, int N) {
    const int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= N) return;

    const int value = input[tid];
    __shared__ int shared_mask[256];
    __syncthreads();

    shared_mask[threadIdx.x] = mask[tid];
    __syncthreads();

    output[threadIdx.x] = value; // WAW data race here: multiple threads write to the same address without coordination
}
