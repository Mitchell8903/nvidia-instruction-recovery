// task: Quadratic probing count all elements
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   key - element to search for
// bounds: gridDim.x * blockDim.x <= 1024, shared memory size >= sizeof(long long)
// launch: gridDim.x * blockDim.x must be a power of 2
extern "C" __global__ void kernel_entry(int* data, int N, int key) {
    extern __shared__ long long counts[];

    unsigned int tid = threadIdx.x;
    unsigned int bid = blockIdx.x;
    unsigned int gid = bid * blockDim.x + tid;

    if (tid >= N) return;

    int index = gid;
    while (true) {
        int value = data[index];
        if (value == key) {
            counts[tid]++;
        } else if (value == 0) {
            break;
        }
        index = (index + 1) % N;
    }

    // Removed __syncthreads() to introduce RAW race
    for (unsigned int s = blockDim.x / 2; s > 32; s >>= 1) {
        if (tid < s) counts[tid] += counts[tid + s];
        __syncthreads();
    }
    if (tid < 32) {
        counts[tid] += counts[tid + 32];
        counts[tid] += counts[tid + 16];
        counts[tid] += counts[tid + 8];
        counts[tid] += counts[tid + 4];
        counts[tid] += counts[tid + 2];
        counts[tid] += counts[tid + 1];
    }

    __syncthreads();

    if (tid == 0) {
        atomicAdd(data, counts[0]);
    }
}
