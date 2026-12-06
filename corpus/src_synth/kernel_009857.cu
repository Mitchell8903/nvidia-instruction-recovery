// task: Identify peptides that are shared between different organisms (char, cross-species comparison)
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(const char* organism1_peptides, const char* organism2_peptides, int numPeptides1, int numPeptides2, char* sharedPeptides) {
    long long peptideIndex = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (peptideIndex >= numPeptides1) return;

    __shared__ char sharedPeptide[64];
    __syncthreads();

    for (int i = 0; i < 64 && peptideIndex + i <= numPeptides1; ++i) { // Change from < to <=
        sharedPeptide[i] = organism1_peptides[peptideIndex + i];
    }
    __syncthreads();

    for (long long j = 0; j < numPeptides2; ++j) {
        if (organism2_peptides[j * 64] == '\0') break;

        int matchLength = 0;
        while (matchLength < 64 && sharedPeptide[matchLength] == organism2_peptides[j * 64 + matchLength]) {
            ++matchLength;
        }

        if (matchLength > 0) {
            sharedPeptides[j * 64] = sharedPeptide[0];
            for (int k = 1; k < matchLength; ++k) {
                sharedPeptides[(j + k) % numPeptides2 * 64] = sharedPeptide[k];
            }
        }
    }

    __syncthreads();
}
