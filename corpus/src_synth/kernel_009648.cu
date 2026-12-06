// task: Perform parallel string comparison for peptide sequence identity (char, boolean output)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   seq1 - pointer to first sequence (char*), len1 - length of first sequence (int)
//        seq2 - pointer to second sequence (char*), len2 - length of second sequence (int)
//        output - pointer to output array (bool*)
// bounds: seq1, seq2 must be non-null and valid for lengths len1, len2
// launch: grid stride loop with block size 256

__device__ bool compareChars(char a, char b) {
    return a == b;
}

extern "C" __global__ void kernel_entry(const char* seq1, int len1, const char* seq2, int len2, bool* output) {
    long long globalIdx = blockIdx.x * blockDim.x + threadIdx.x;
    if (globalIdx >= len1 || globalIdx >= len2) return;

    __shared__ char sharedSeq1[256];
    __shared__ char sharedSeq2[256];

    int tid = threadIdx.x;
    if (tid < len1 && globalIdx + tid < len1) {
        sharedSeq1[tid] = seq1[globalIdx + tid];
    }
    if (tid < len2 && globalIdx + tid < len2) {
        sharedSeq2[tid] = seq2[globalIdx + tid];
    }

    bool isEqual = compareChars(sharedSeq1[tid], sharedSeq2[tid]);
    output[globalIdx] = isEqual;
}
