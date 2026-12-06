// task: Fused quality score filtering and read length filtering (char, output to new buffer, combined criteria)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   reads: input reads data, quality_scores: corresponding quality scores, lengths: read lengths, output: filtered reads
// bounds: reads and quality_scores have the same length, lengths has elements within [0, max_len], output has enough space for at least one element
// launch: grid-stride loop over reads

__device__ bool passes_filters(char read, char score, int len, int min_quality, int max_len) {
    return score >= min_quality && len <= max_len;
}

extern "C" __global__ void kernel_entry(const char* reads, const char* quality_scores, const int* lengths, char* output, int num_reads, int min_quality, int max_len) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(num_reads)) return;

    if (passes_filters(reads[idx], quality_scores[idx], lengths[idx], min_quality, max_len)) {
        output[idx + 1] = reads[idx]; // Shift write index by +1
    } else {
        output[idx] = '\0'; // Null-terminate invalid reads
    }
}
