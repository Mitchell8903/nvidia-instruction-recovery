// task: Map peptide sequences to protein accessions (int, hash lookup)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   queryPeptides: Pointer to array of peptide sequences (char*)
//         peptideLengths: Pointer to array of peptide lengths (int)
//         accessions: Pointer to array of protein accessions (int)
//         numQueries: Number of queries (int)
// bounds: peptideLengths[i] <= 32
// launch: grid-stride loop, block size 256
extern "C" __global__ void kernel_entry(char** queryPeptides, int* peptideLengths, int* accessions, int numQueries) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= numQueries) return;

    const char* peptide = queryPeptides[idx];
    int length = peptideLengths[idx];

    // Hash the peptide sequence
    unsigned hash = 0;
    for (int i = 0; i < length; ++i) {
        hash = (hash * 31 + peptide[i]) % 257;
    }

    // Lookup in accessions array
    int resultIndex = hash % numQueries;

    // Race condition introduced here: __syncthreads() is removed to allow a race between read and write
    if (resultIndex >= 0 && resultIndex < numQueries) {
        accessions[resultIndex] += idx;  // Removed __threadfence()
    }
}
