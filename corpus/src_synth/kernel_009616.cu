// task: Identify peptides with modified N- or C-termini (char, pattern matching)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   peptide: input peptide sequence (char*), length: length of peptide (int), patternN: N-terminal modification pattern (const char*), patternC: C-terminal modification pattern (const char*)
// bounds: peptide is null-terminated, length is non-negative, patternN and patternC are valid null-terminated strings
// launch: any

__device__ bool matchesPattern(const char* peptide, int index, const char* pattern) {
    while (*pattern != '\0') {
        if (peptide[index++] != *pattern++) return false;
    }
    return true;
}

extern "C" __global__ void kernel_entry(char* peptide, int length, const char* patternN, const char* patternC) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= length) return;

    bool isModified = false;
    if (idx == 0 && matchesPattern(peptide, idx, patternN)) isModified = true; // N-terminal
    if (idx == length - 1 && matchesPattern(peptide, idx, patternC)) isModified = true; // C-terminal

    __shared__ char shared[256];
    shared[threadIdx.x] = isModified;
    // Removed the __syncthreads() here

    int globalIdx = blockIdx.x * blockDim.x + threadIdx.x;
    if (globalIdx < length) {
        peptide[globalIdx] += static_cast<char>(shared[threadIdx.x]); // Race condition here
    }
}
