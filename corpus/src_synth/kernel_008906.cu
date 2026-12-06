// task: Encode DNA sequences for suffix array construction (2-bit packing, `unsigned int`)
// injection_type: divergent_thread

#include <cuda_runtime.h>

__device__ unsigned char base_to_code(char base) {
    switch(base) {
        case 'A': return 0;
        case 'C': return 1;
        case 'G': return 2;
        case 'T': return 3;
        default: return 4; // Invalid base, use 4 to mark
    }
}

__device__ unsigned int pack_suffix(const char* suffix, int len) {
    unsigned int packed = 0;
    for (int i = 0; i < len; ++i) {
        packed <<= 2;
        packed |= base_to_code(suffix[i]);
    }
    return packed;
}

extern "C" __global__ void kernel_entry(const char* __restrict__ input, unsigned int* __restrict__ output, int length) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < length) {
        if (threadIdx.x % 2 == 0) { // Introduce barrier divergence
            __syncthreads();
        }
        output[idx] = pack_suffix(&input[idx], length - idx);
    }
}
