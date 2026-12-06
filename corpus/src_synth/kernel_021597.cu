// task: Initialize int population from a lookup table stored in texture memory.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   lookupTable : pointer to texture memory where lookup values are stored
// bounds: lookupTable must be accessible by all threads and indices must be within [0, 127]
// launch: gridDim.x * blockDim.x >= 128

extern "C" __global__ void kernel_entry(int* population, const int* lookupTable) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= 127) {  // Introduce out-of-bounds write by changing '<' to '<='
        population[idx] = lookupTable[idx];
    }
}
