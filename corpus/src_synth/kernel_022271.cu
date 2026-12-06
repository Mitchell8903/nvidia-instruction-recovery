// task: Apply specific gene mutation to int chromosomes, targeting problematic genes.
// injection_type: safe

#include <cuda_runtime.h>

// args:   chroms (pointer to input/output int chromosomes), length (length of each chromosome)
// bounds: length > 0
// launch: grid-stride loop over chromosomes, block size should be large enough to handle the mutation logic

__device__ void apply_mutation(int* chrom, long long idx) {
    // Example mutation logic: flip a bit at random position
    int pos = idx % 32; // Assuming 32-bit int for simplicity
    chrom[idx] ^= (1 << pos);
}

extern "C" __global__ void kernel_entry(int* chroms, long long length) {
    for (long long i = blockIdx.x * blockDim.x + threadIdx.x; i < length; i += blockDim.x * gridDim.x) {
        apply_mutation(chroms, i);
    }
}
