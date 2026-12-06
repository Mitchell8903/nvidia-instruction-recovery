// task: Uniform crossover on bitstring chromosomes, using warp-level primitives for bit manipulation.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   chrom1: input chromosome 1, chrom2: input chromosome 2, outChrom: output chromosome
// bounds: chrom1, chrom2 have the same length (multiple of warp size), outChrom has same length
// launch: gridDim.x * blockDim.x must be multiple of warpSize

__device__ __forceinline__ unsigned int bitXor(unsigned int a, unsigned int b) {
    return a ^ b;
}

extern "C" __global__ void kernel_entry(char* chrom1, char* chrom2, char* outChrom) {
    const unsigned int tid = threadIdx.x;
    const unsigned int wid = tid / 32;
    const unsigned int laneId = tid & 0x1F;

    unsigned int* chrom1Ptr = reinterpret_cast<unsigned int*>(chrom1);
    unsigned int* chrom2Ptr = reinterpret_cast<unsigned int*>(chrom2);
    unsigned int* outChromPtr = reinterpret_cast<unsigned int*>(outChrom);

    const long long idx = static_cast<long long>(blockIdx.x * blockDim.x + tid) / 32;
    if (idx < chrom1Ptr[blockDim.x]) {
        // Move __syncthreads() to before the write instead of after it
        __syncthreads();
        outChromPtr[tid] = bitXor(chrom1Ptr[idx], chrom2Ptr[idx]);
    }
}
