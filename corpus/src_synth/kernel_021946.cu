// task: Initialize int population with a pattern and random perturbations.
// injection_type: safe

#include <cuda_runtime.h>

// args:   pop:  output array of integers to initialize
//         size: number of elements in the population
//         base_val: base value for the pattern
//         perturbation: range of random perturbations around base_val
// bounds: size > 0, base_val, perturbation are within int range
// launch: grid-stride loop over size, block size <= size

extern "C" __global__ void kernel_entry(int* pop, int size, int base_val, int perturbation) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    // Initialize with a pattern and random perturbations
    int value = base_val + ((idx % perturbation) - (perturbation / 2));
    pop[idx] = value;
}
