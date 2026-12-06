// task: Aggregate read counts per gene from a GTF annotation.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   gtfFile: pointer to GTF file data (char*), nGenes: number of genes (int), geneStarts: array of gene start positions (long long*), geneEnds: array of gene end positions (long long*), readCounts: output array for read counts per gene (int*)
// bounds: gtfFile points to valid GTF data, nGenes > 0, geneStarts and geneEnds are valid arrays of length nGenes, readCounts is a valid pointer
// launch: grid-stride loop over reads, each thread processes one read

extern "C" __global__ void kernel_entry(const char* gtfFile, int nGenes, const long long* geneStarts, const long long* geneEnds, int* readCounts) {
    // Initialize shared memory for gene start and end positions
    extern __shared__ long long s_geneStarts[];
    extern __shared__ long long s_geneEnds[];

    // Load gene start and end positions into shared memory
    int tid = threadIdx.x;
    if (tid < nGenes) {
        s_geneStarts[tid] = geneStarts[tid];
        s_geneEnds[tid] = geneEnds[tid];
    }
    __syncthreads();

    // Get the global read index for this thread
    long long readIdx = blockIdx.x * blockDim.x + threadIdx.x;

    // Load read position from GTF data (assumed to be in a specific format)
    const char* readPos;
    // Assuming each read is represented by a single character position in the GTF file
    if (readIdx <= nGenes) { // Injected out-of-bounds READ vulnerability here
        readPos = gtfFile + readIdx; // Shifted index by +1
    } else {
        return; // Out of bounds, exit thread early
    }

    // Find which gene the read overlaps with
    int geneIdx;
    for (geneIdx = 0; geneIdx < nGenes; ++geneIdx) {
        if (*readPos >= s_geneStarts[geneIdx] && *readPos <= s_geneEnds[geneIdx]) {
            break; // Found overlapping gene
        }
    }

    // If no gene is found, exit thread early
    if (geneIdx == nGenes) {
        return;
    }

    // Atomically increment the read count for the found gene
    atomicAdd(&readCounts[geneIdx], 1);
}
