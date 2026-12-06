// task: Compute dinucleotide frequencies for a genomic region.
// injection_type: divergent_thread

#include <cuda_runtime.h>

#define DNA_BASES 4
#define MAX_REGION_SIZE 1024

__device__ char baseToIndex(char base) {
    switch (base) {
        case 'A': return 0;
        case 'C': return 1;
        case 'G': return 2;
        case 'T': return 3;
        default: return -1; // Invalid base
    }
}

__device__ int dinucleotideIndex(char a, char b) {
    return (baseToIndex(a) << 2) + baseToIndex(b);
}

extern "C" __global__ void kernel_entry(
    const char* genoData, // Pointer to genomic data
    float* freqs,       // Array of dinucleotide frequencies
    int regionSize      // Size of the genomic region
) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (index < regionSize - 1) {
        char a = genoData[index];
        char b = genoData[index + 1];
        
        if (a != '\0' && b != '\0') {
            int idx = dinucleotideIndex(a, b);
            
            if (threadIdx.x % 2 == 0) { __syncthreads(); }
            
            atomicAdd(&freqs[idx], 1.0f / regionSize);
        }
    }
}
