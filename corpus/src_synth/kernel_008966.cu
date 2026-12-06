// task: Batched alignment of short reads to a reference (int, global memory, small query/ref pairs)
// injection_type: safe

#include <cuda_runtime.h>

// args:   reads: pointer to short reads data, reference: pointer to reference data, results: pointer to alignment results
// bounds: reads is a 2D array of shape [batch_size, read_length], reference is a 1D array of length ref_length, results is a 1D array of length batch_size
// launch: gridDim.x = batch_size, blockDim.x = read_length

__device__ int align_short_read(const short* reads, const int* reference, int read_length, int ref_length) {
    int query_index = blockIdx.x * blockDim.x + threadIdx.x;
    if (query_index >= read_length) return -1;

    int best_score = INT_MIN;
    for (int ref_index = 0; ref_index <= ref_length - read_length; ++ref_index) {
        int score = 0;
        for (int i = 0; i < read_length; ++i) {
            if (reads[query_index * read_length + i] == reference[ref_index + i]) {
                score++;
            }
        }
        best_score = max(best_score, score);
    }

    return best_score;
}

extern "C" __global__ void kernel_entry(const short* reads, const int* reference, int* results, int batch_size, int read_length, int ref_length) {
    int result_index = blockIdx.x * blockDim.x + threadIdx.x;
    if (result_index >= batch_size) return;

    int best_score = align_short_read(&reads[result_index * read_length], reference, read_length, ref_length);
    results[result_index] = best_score;
}
