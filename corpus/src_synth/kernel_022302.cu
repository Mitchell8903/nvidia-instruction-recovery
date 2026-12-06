// task: Apply small perturbation mutation to float genes, always staying close to original.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   genes: input gene values, perturbation: mutation strength
// bounds: genes is at least 1 element long; perturbation is a float
// launch: grid-stride loop over all genes

__device__ float apply_perturbation(float gene, float perturbation) {
    return __fmaf_rn(gene, perturbation, gene);
}

extern "C" __global__ void kernel_entry(float* genes, float perturbation) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= 0 && idx < gridDim.x * blockDim.x) {
        if (threadIdx.x % 2 == 0) {  // Divergent thread block
            __syncthreads();         // Introduce barrier divergence
        }
        genes[idx] = apply_perturbation(genes[idx], perturbation);
    }
}
