// task: Identify peptides with specific amino acid substitutions (char, string diff)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   inputPeptides: pointer to array of peptide strings
// bounds: inputPeptides is a valid pointer to an array of null-terminated strings
//         peptideLengths is a valid pointer to an array of lengths corresponding to each peptide
// launch: gridDim.x * blockDim.x >= number of peptides

__device__ bool hasSubstitution(const char* peptide, const int* substitutions, int substitutionCount) {
    for (int i = 0; i < substitutionCount; ++i) {
        if (peptide[substitutions[i]] != '\0') {
            return true;
        }
    }
    return false;
}

extern "C" __global__ void kernel_entry(const char* inputPeptides, const int* peptideLengths, const int* substitutions, int substitutionCount, bool* results) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return;

    const char* peptide = &inputPeptides[idx];
    const int length = peptideLengths[idx];
    const bool hasSub = hasSubstitution(peptide, substitutions, substitutionCount);

    results[idx] = hasSub; // OUT-OF-BOUNDS WRITE: change to results[idx + 1]
}
