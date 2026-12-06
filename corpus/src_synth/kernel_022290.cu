// task: Replacement strategy: Deterministic crowding, pairing parents with offspring for survival.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   char* parents - input parent population
//         char* offspring - input offspring population
//         char* survivors - output survivor population
// bounds: parents and offspring are of equal size and non-empty
// launch: grid-stride loop, 1 block per element, linear index

__device__ int deterministic_crowding(char parent, char offspring) {
    return (parent > offspring) ? parent : offspring;
}

extern "C" __global__ void kernel_entry(char* parents, char* offspring, char* survivors) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < gridDim.x * blockDim.x) {
        survivors[idx + 1] = deterministic_crowding(parents[idx], offspring[idx]); // OOB WRITE
    }
}
