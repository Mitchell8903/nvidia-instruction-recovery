// task: Data shuffling for training (int, random permutation)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   data: pointer to input data, size: number of elements
// bounds: size > 0
// launch: grid-stride loop with block size of power of two less than or equal to 256

__device__ int random(int seed) {
    return (seed * 1103515245 + 12345) & 0x7FFFFFFF;
}

extern "C" __global__ void kernel_entry(int* data, int size) {
    __shared__ int shared[256];
    int tid = threadIdx.x;
    int gid = blockIdx.x * blockDim.x + threadIdx.x;

    if (gid < size) {
        shared[tid] = data[gid];
    } else {
        shared[tid] = 0;
    }

    __syncthreads();

    int shuffle_idx = random(gid);
    if (shuffle_idx < size) {
        data[gid] = shared[shuffle_idx % blockDim.x + 1]; // oob write
    }
}
