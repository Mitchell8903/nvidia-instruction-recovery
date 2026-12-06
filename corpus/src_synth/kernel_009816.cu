// task: Perform parallel string matching for multiple peptide sequences against a reference (char, `coop_group::grid`)
// injection_type: oob_read

#include <cuda_runtime.h>

#define MIN(a, b) ((a) < (b) ? (a) : (b))
#define MAX(a, b) ((a) > (b) ? (a) : (b))

__device__ bool matchPeptide(const char* peptide, const char* reference, int peptideLen, int refLen) {
    if (peptideLen > refLen) return false;
    for (int i = 0; i < peptideLen; ++i) {
        if (peptide[i] != reference[i]) return false;
    }
    return true;
}

extern "C" __global__ void kernel_entry(const char* peptides, const char* references, int* results, int numPeptides, int refLen) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= numPeptides) return;

    const char* peptide = peptides + idx * refLen;
    bool match = false;
    for (int i = 0; i <= refLen; ++i) { // Out-of-bounds read here
        if (matchPeptide(peptide, references + i * refLen, refLen, refLen)) {
            match = true;
            break;
        }
    }

    results[idx] = match ? 1 : 0;
}
