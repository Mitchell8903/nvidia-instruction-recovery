// task: Sort `unsigned char` key-int value pairs using Counting sort (range 0-255)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   keys: input array of unsigned chars, values: input/output array of ints
// bounds: 1 <= num_keys <= MAX_THREADS_PER_BLOCK * gridDim.x
// launch: kernel_entry<<<(num_keys + MAX_THREADS_PER_BLOCK - 1) / MAX_THREADS_PER_BLOCK, MAX_THREADS_PER_BLOCK>>>(keys, values)

__device__ __forceinline__
unsigned int atomicAdd(volatile unsigned int* address, unsigned int val)
{
    return atomicAdd(address, val);
}

extern "C" __global__ void kernel_entry(unsigned char* keys, int* values)
{
    const int num_keys = blockDim.x * gridDim.x;
    const int idx = threadIdx.x + blockIdx.x * blockDim.x;

    if (idx >= num_keys) {
        return;
    }

    unsigned int key = keys[idx];
    atomicAdd(values + key, 1); // Race condition introduced here
}
