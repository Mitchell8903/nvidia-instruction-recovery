// task: Counting sort with global atomic operations for histogram updates (unsigned int)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   counts - output array of counts, size - number of elements, keys - input array of keys
// bounds: counts must have at least size + 1 elements
// launch: global atomic operations used for histogram updates

__device__ void atomic_increment(unsigned int* counts, unsigned int index) {
    atomicAdd(&counts[index], 1);
}

extern "C" __global__ void kernel_entry(unsigned int* counts, unsigned int size, const unsigned int* keys) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < size) {
        // Removed __syncthreads() to introduce WAR race
        atomic_increment(counts, keys[index]);
    }
}
