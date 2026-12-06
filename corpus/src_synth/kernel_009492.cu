// task: Apply N-terminal acetylation mass shift to peptide (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   peptide: input float array representing peptide masses, n_termini: number of terminal sites, mass_shift: acetylation mass shift
// bounds: peptide size > 0, n_termini <= peptide size, mass_shift is a valid float
// launch: grid stride loop, shared memory not used

extern "C" __global__ void kernel_entry(float* peptide, int n_termini, float mass_shift) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (threadIdx.x % 2 == 0) {
        peptide[idx] += mass_shift;
        __syncthreads();
    }
}
