// task: Calculate the entropy of mixing for a binary alloy (double, statistical calculation)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   nParticles: int, number of particles in the alloy
// bounds: nParticles > 0
// launch: nBlocks * nThreads == nParticles

extern "C" __global__ void kernel_entry(int* d_nParticles, double* d_entropy) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= *d_nParticles) return;

    // Example entropy calculation for a binary alloy
    double pA = 0.5; // Probability of element A at position idx
    double pB = 1 - pA; // Probability of element B at position idx

    double entropy = -pA * log2(pA) - pB * log2(pB);
    
    if (threadIdx.x % 2 == 0) {
        __syncthreads();
    }
    
    atomicAdd(d_entropy, entropy);
}
