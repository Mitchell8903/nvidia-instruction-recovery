// task: Perform float in-place random permutation of a population array
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   population: input/output array to be permuted, size: number of elements in the population
// bounds: size > 0
// launch: grid-stride loop with block size of at least 1 and any positive grid size
extern "C" __global__ void kernel_entry(float* population, int size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    float rand_val = __sinf((float)(idx * 289137) * 0.5f);
    int swap_idx = (int)((rand_val * size) - 0.5f);

    if (swap_idx < idx || swap_idx >= size) {
        swap_idx = idx; // Ensure valid index for in-place permutation
    }

    float temp = population[idx];
    population[idx] = population[swap_idx + 1]; // Shift read index by +1
    population[swap_idx] = temp;
}
