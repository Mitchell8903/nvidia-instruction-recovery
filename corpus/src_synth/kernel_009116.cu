// task: Batched generation of canonical k-mers from DNA reads (int, `__brev` for reverse complement, packed)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   d_reads: input DNA reads as int-packed 12-bp kmers
//        d_results: output canonical k-mers as int-packed 12-bp kmers
// bounds: gridDim.x * blockDim.x must be at least the number of reads
// launch: 1D launch with number of blocks equal to the number of reads

extern "C" __global__ void kernel_entry(int* d_reads, int* d_results) {
    const int tid = threadIdx.x + blockIdx.x * blockDim.x;
    // if (tid >= gridDim.x * blockDim.x) return; // Removed bounds check
    int read = d_reads[tid];
    int rev_comp = __brev(read) >> 12; // Reverse complement and shift to lower bits

    if ((read & 0xF3F3F3FF) != read) { // Check for invalid bases
        d_results[tid] = -1; // Mark as invalid
        return;
    }

    if (read < rev_comp) {
        d_results[tid] = read; // Use the canonical forward k-mer
    } else {
        d_results[tid + 1] = rev_comp; // Shifted write index by +1
    }
}
