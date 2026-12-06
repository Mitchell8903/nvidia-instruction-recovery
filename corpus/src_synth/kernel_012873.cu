// task: Block-level inclusive prefix sum of int vector
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ void inclusive_prefix_sum(int* data, long long size) {
    __shared__ int shared_data[256];
    int tid = threadIdx.x;
    int bid = blockIdx.x;
    int i = (bid * blockDim.x + tid);

    if (i >= size) return;

    shared_data[tid] = data[i];
    __syncthreads();

    for (int s = 1; s < blockDim.x; s *= 2) {
        if (tid >= s) {
            shared_data[tid] += shared_data[tid - s];
        }
        __syncthreads();
    }

    if (tid == 0) {
        data[i] = shared_data[0]; // OOB read here
    } else {
        data[i] = shared_data[tid];
    }
}

extern "C" __global__ void kernel_entry(int* data, long long size) {
    inclusive_prefix_sum(data, size);
}
