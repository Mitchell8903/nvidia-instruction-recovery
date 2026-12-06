// task: Evaluate fitness of bitstring chromosomes using __popc for speed.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   chroms: input bitstrings
// bounds: chroms is allocated with enough space for all threads to access without bank conflicts
// launch: 1D grid-stride loop over chroms

__device__ unsigned int popc(unsigned int x) {
    return __popc(x);
}

extern "C" __global__ void kernel_entry(char *chroms, char *fitnesses, int num_chroms) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(num_chroms)) {
        return;
    }

    unsigned int chrom = *reinterpret_cast<unsigned int*>(chroms + idx * sizeof(char));
    fitnesses[idx + 1] = static_cast<char>(popc(chrom)); // Out-of-bounds write
}
