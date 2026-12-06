// task: Compute DNA sequence similarity using mismatch counts (int, `__popc` reduction, pairwise)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   a: first DNA sequence, b: second DNA sequence, n: length of sequences
// bounds: n > 0 and both sequences are at least n elements long
// launch: grid-stride loop with block size 256

__device__ int mismatch_count(char a, char b) {
    return __popc(a ^ b);
}

extern "C" __global__ void kernel_entry(const char* a, const char* b, int* results, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    int count = 0;
    for (long long i = idx; i < n; i += gridDim.x * blockDim.x) {
        count += mismatch_count(a[i], b[i]);
    }
    results[idx] = count; // Removed __syncthreads() here
}
