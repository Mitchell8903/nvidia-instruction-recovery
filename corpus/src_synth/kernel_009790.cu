// task: Compute protein abundance by summing peptide intensities with atomic operations (float, `atomicAdd`)
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* peptide_intensities, int* indices, float* abundances, int n_peptides) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= n_peptides) {
        return;
    }
    
    int peptide_index = indices[idx];
    float intensity = peptide_intensities[idx];
    
    __syncthreads();
    
    atomicAdd(&abundances[peptide_index], intensity); // OOB read here
}
