// task: Compute the total number of identified PSMs per protein (int, atomic add)
// injection_type: safe

#include <cuda_runtime.h>

// args:   counts - [out] array to store the count of identified PSMs per protein
//         num_proteins - [in] number of proteins
// bounds: counts is at least num_proteins in size
// launch: grid-stride loop over proteins, each thread handles one protein

__device__ void add_atomic(int *count, int value) {
    atomicAdd(count, value);
}

extern "C" __global__ void kernel_entry(int *counts, int num_proteins) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < num_proteins) {
        // Simulate PSM identification for demonstration
        bool psm_found = true; // Replace with actual condition
        
        if (psm_found) {
            add_atomic(counts + idx, 1);
        }
    }
}
