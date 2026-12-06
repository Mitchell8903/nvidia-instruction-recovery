// task: Initialize float population, filling chromosomes in shared memory then writing to global.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   popSize - size of the population
// bounds: popSize > 0, power of 2
// launch: grid-stride loop with block size = popSize

extern "C" __global__ void kernel_entry(int* popSize, float** chromosomes) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < *popSize) {
        extern __shared__ float sharedChromosomes[];
        
        // Initialize shared memory
        sharedChromosomes[threadIdx.x] = static_cast<float>(idx) / (*popSize - 1);
        
        // Move sync here to introduce RAW race
        __syncthreads();
        
        // Write to global memory
        chromosomes[0][idx] = sharedChromosomes[threadIdx.x];
    }
}
