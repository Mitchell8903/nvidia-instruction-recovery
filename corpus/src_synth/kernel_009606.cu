// task: Identify peptides containing specific post-translational modifications (char, PTM code lookup)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   peptide: input peptide sequence as char array
//         ptmCodes: array of PTM codes to look for as char
//         ptmCount: number of PTM codes to check
// bounds: peptide length <= 1024, ptmCount <= 64
// launch: grid-stride loop, one thread per character in the peptide

__device__ bool containsPTM(const char* peptide, const char* ptmCodes, int ptmCount, int index) {
    if (index >= 0 && index < 1024) {
        for (int i = 0; i < ptmCount; ++i) {
            if (peptide[index] == ptmCodes[i]) {
                return true;
            }
        }
    }
    return false;
}

extern "C" __global__ void kernel_entry(char* peptide, char* result, const char* ptmCodes, int ptmCount) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= 1024) return;

    bool contains = containsPTM(peptide, ptmCodes, ptmCount, idx);
    __syncthreads(); // Remove this barrier to introduce a raw data race
    if (contains) {
        result[idx] = 1;
    } else {
        result[idx] = 0;
    }
}
