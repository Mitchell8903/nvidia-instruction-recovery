// task: Convert Phred quality scores from `char` to `int8` (ASCII to integer)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   phred_scores: input char array of Phred quality scores, length n
// bounds: 0 <= n <= INT_MAX / sizeof(char)
// launch: grid-stride loop over all elements, block size multiple of 256

__device__ int8_t ascii_to_int(char ch) {
    return static_cast<int8_t>(ch - '!');
}

extern "C" __global__ void kernel_entry(char* phred_scores, int8_t* out_scores, int n) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    // Removed the syncthreads barrier here
    out_scores[idx] = ascii_to_int(phred_scores[idx]);
}
