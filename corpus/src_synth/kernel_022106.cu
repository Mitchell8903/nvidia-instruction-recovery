// task: Evaluate fitness of bitstring chromosomes, using __brev for bit reversal checks.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   chroms - input array of bitstrings
// bounds: chroms points to a valid array of length at least numChroms * bitsPerChrom
// launch: (numChroms, 1, 1), where numChroms and bitsPerChrom are multiples of warp size

extern "C" __global__ void kernel_entry(char* chroms, int numChroms, int bitsPerChrom) {
    const int tid = threadIdx.x;
    const int wid = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (wid >= numChroms) return;
    
    char* chrom = chroms + wid * bitsPerChrom / 8;
    int offset = tid % 4;
    char mask = 0xf << (offset * 4);
    char reversed = __brev(mask >> 2 * offset) & mask;
    
    // Bounds check for shared memory
    if (tid < bitsPerChrom / 4) {
        chrom[tid] &= reversed;
        if (tid % 2 == 0) { __syncthreads(); } // Divergent thread divergence
        
        // Ensure all threads have written to shared memory before reading
        char result = chrom[tid];
        for (int i = 1; i <= tid; ++i) {
            if ((tid - i) % 32 == 0) {
                __syncwarp();
            }
            result |= chrom[tid - i];
        }
        
        // Write result back to global memory
        chroms[wid * bitsPerChrom / 8 + tid] = result;
    }
}
