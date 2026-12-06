// task: Compute normalized sequence identity for aligned protein sequences.
// injection_type: safe

#include <cuda_runtime.h>

// args:   a: pointer to first aligned sequence, b: pointer to second aligned sequence, len: length of sequences, out: output device pointer
// bounds: a and b are at least len elements long
// launch: grid size = (len + 255) / 256, block size = 256

__device__ float match_score(char aa1, char aa2) {
    if (aa1 == aa2) return 1.0f;
    else return 0.0f;
}

extern "C" __global__ void kernel_entry(const char* a, const char* b, int len, float* out) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < len) {
        float score = match_score(a[idx], b[idx]);
        atomicAdd(out, score);
    }
}
