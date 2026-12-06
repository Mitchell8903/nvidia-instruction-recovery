// task: Find palindromic sequences in a genomic region.
// injection_type: safe

#include <cuda_runtime.h>

__device__ bool is_palindrome(const char* sequence, int length) {
    for (int i = 0; i < length / 2; ++i) {
        if (sequence[i] != sequence[length - i - 1]) {
            return false;
        }
    }
    return true;
}

extern "C" __global__ void kernel_entry(const char* sequences, int* results, int num_sequences, int max_length) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_sequences) {
        return;
    }

    const char* sequence = &sequences[idx * max_length];
    int length = max_length;

    bool is_palindromic = is_palindrome(sequence, length);
    results[idx] = is_palindromic ? 1 : 0;
}
