// task: Deduplicate an unsorted int array using a Bloom filter for probabilistic uniqueness.
// injection_type: war_data_race

#include <cuda_runtime.h>

#define BLOOM_SIZE 1024

// args:   inputArray - pointer to the input int array
// bounds: inputSize <= 1024, no negative values in inputArray
__device__ bool bloomFilter[BLOOM_SIZE] = {false};

extern "C" __global__ void kernel_entry(int* inputArray, int inputSize) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= inputSize) return;

    int value = inputArray[index];
    bloomFilter[value % BLOOM_SIZE] = true; // Removed __syncthreads() here
    if (!bloomFilter[value % BLOOM_SIZE]) {
        // Intentionally left empty to introduce race condition
    }
}
