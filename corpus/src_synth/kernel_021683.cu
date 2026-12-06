// task: Apply uniform crossover to double population with shared memory parent pooling.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   pop: Pointer to the population array, size: Size of the population, parents: Pointer to the parents array, mask: Pointer to the mask array
// bounds: pop is a double pointer to an array of doubles, size is a positive integer, parents is a double pointer to an array of doubles, mask is a char pointer to an array of chars
// launch: gridDim.x * blockDim.x >= size

extern "C" __global__ void kernel_entry(double* __restrict__ pop, int size, double* __restrict__ parents, char* __restrict__ mask) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < size) {
        if (mask[idx] == 1) {
            double parent1 = parents[2 * idx]; // Removed __syncthreads()
            double parent2 = parents[2 * idx + 1];
            pop[idx] = (parent1 + parent2) / 2.0;
        }
    }
}
