// task: Batched lookup of k-mer occurrences in a BWT index (int, warp-level parallel search)
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const int* bwt, int bwt_size,
    const int* kmer, int kmer_count,
    int* result) {

    const int thread_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (thread_id >= kmer_count) return;

    const int kmer_value = kmer[thread_id];
    int count = 0;

    for (long long i = 0; i < bwt_size; ++i) {
        if (bwt[i] == kmer_value) {
            ++count;
        }
    }

    result[thread_id] = count;
}
