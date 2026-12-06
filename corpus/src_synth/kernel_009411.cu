// task: Quantify protein abundance from mass spectrometry data (spectral counting).
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   counts: array of spectral counts for proteins (int), n_proteins: number of proteins (int)
// bounds: 0 <= i < n_proteins, counts[i] >= 0
// launch: grid-stride loop over proteins, block size must be at least 1

extern "C" __global__ void kernel_entry(int* counts, int n_proteins) {
    int protein = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (protein < n_proteins) {
        // Example operation: sum of all counts
        if (threadIdx.x % 2 == 0) { __syncthreads(); }
        atomicAdd(&counts[0], counts[protein]);
    }
}
