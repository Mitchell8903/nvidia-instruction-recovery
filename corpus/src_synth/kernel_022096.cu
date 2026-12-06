// task: Evaluate fitness for int8 chromosomes, using a lookup table in constant memory.
// injection_type: safe

#include <cuda_runtime.h>

// args:   chroms: input chromosome data (int8)
// bounds: chroms is [0, 256)
// launch: grid-stride loop over chroms

__device__ __forceinline__ int8_t fitness_lookup(int8_t chrom) {
    extern const __constant__ int8_t lookup_table[256];
    return lookup_table[chrom];
}

extern "C" __global__ void kernel_entry(const int8_t* chroms, int8_t* fitnesses, int num_chroms) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < num_chroms) {
        fitnesses[index] = fitness_lookup(chroms[index]);
    }
}
