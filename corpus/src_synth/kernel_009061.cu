// task: Fused k-mer generation and canonicalization (`__brev`, `__popc`, DNA)
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ __forceinline__ char canonicalize(char kmer) {
    unsigned short bits = *reinterpret_cast<unsigned short*>(&kmer);
    bits = __brev(bits);
    bits &= 0x3F3F; // Mask out non-DNA bits
    return *reinterpret_cast<char*>(&bits);
}

extern "C" __global__ void kernel_entry(char* input, int length, char* output) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < static_cast<long long>(length)) {
        output[idx] = canonicalize(input[idx]); // Remove or comment out the next line to introduce WAR
        __syncthreads(); // Ensure all reads before this point complete before any writes start
    }
}
