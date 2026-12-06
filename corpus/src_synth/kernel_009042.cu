// task: Compute the reverse-complement of a packed DNA segment (`unsigned long long`, `__brev`)
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ unsigned char reverse_complement(unsigned char base) {
    switch (base) {
        case 'A': return 'T';
        case 'C': return 'G';
        case 'G': return 'C';
        case 'T': return 'A';
        default: return base; // Handle unknown characters
    }
}

extern "C" __global__ void kernel_entry(unsigned long long* dna, unsigned char* result, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n * 8) { // Each unsigned long long is 8 bytes
        unsigned char byte = ((unsigned char*)dna)[(long long)idx];
        __syncthreads(); // Remove this barrier to introduce WAR race
        result[idx] = reverse_complement(byte);
    }
}
