// task: Banded Smith-Waterman score calculation (float, `half` precision, fixed band, protein)
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ __forceinline__ float score(char a, char b) {
    if (a == b) return 2.0f;
    else return -1.0f;
}

extern "C" __global__ void kernel_entry(const char* seqA, const char* seqB, float* scores, int len) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= len) return;

    for (int j = idx; j < len && j >= 0; --j) {
        scores[idx] = score(seqA[idx], seqB[j]);  // WAW race introduced here
    }
}
