// task: Reconstruct Lambda baryons from proton-pion pairs (double)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   proton_pion_pairs: Pointer to an array of proton-pion pairs (each pair is two floats)
// bounds: Each block processes a fixed number of pairs, and each thread within a block processes one pair.
// launch: Grid-stride loop used to process all pairs. blockIdx.x * blockDim.x + threadIdx.x should always be within bounds.

__device__ float reconstruct_baryon(float proton, float pion) {
    // Example reconstruction formula (simple sum)
    return proton + pion;
}

extern "C" __global__ void kernel_entry(const float* proton_pion_pairs, float* baryons) {
    long long pair_index = blockIdx.x * blockDim.x + threadIdx.x;
    if (pair_index < gridDim.x * blockDim.x) {
        float proton = proton_pion_pairs[pair_index * 2];
        float pion = proton_pion_pairs[pair_index * 2 + 1];
        __syncthreads(); // Moved inside a divergent block
        baryons[pair_index] = reconstruct_baryon(proton, pion);
    }
}
