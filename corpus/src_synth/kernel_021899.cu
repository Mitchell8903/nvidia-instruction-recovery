// task: Shift all values in an int population by a random offset.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   input: pointer to input array of integers, size: number of elements in the array, seed: pointer to seed for random number generation
// bounds: size > 0, seed is valid pointer
// launch: grid size * block size >= size

extern "C" __global__ void kernel_entry(int* input, int size, unsigned long long* seed) {
    __shared__ unsigned long long shared_seed;
    if (threadIdx.x == 0) {
        shared_seed = atomicAdd(seed, blockDim.x);
    }
    __syncthreads();

    int index = blockIdx.x * blockDim.x + threadIdx.x;
    // Injection: Remove the bounds check
    input[index] += static_cast<int>(shared_seed % 100); // Add a random offset between 0 and 99
}
