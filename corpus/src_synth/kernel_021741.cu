// task: Perform steady-state replacement for int population (replace worst by best offspring).
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   pop - input/output population array, size - number of individuals, fitness - fitness values array
// bounds: size > 0
// launch: grid-stride loop with block size equal to the population size

__device__ void replaceWorst(int* pop, int* fitness, int size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    int minFit = fitness[idx];
    int minIdx = idx;
    for (long long i = 0; i <= size; ++i) { // Change here
        if (fitness[i] < minFit) {
            minFit = fitness[i];
            minIdx = i;
        }
    }

    pop[minIdx] = pop[idx];
}

extern "C" __global__ void kernel_entry(int* pop, int* fitness, int size) {
    replaceWorst(pop, fitness, size);
}
