// task: Ungapped seed extension (forward and backward, int, DNA)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   query_seq: query sequence data (int), query_len: length of query sequence (int), ref_seq: reference sequence data (int), ref_len: length of reference sequence (int), seed_start: starting index for the seed (int)
// bounds: 0 <= seed_start < min(query_len, ref_len), query_len > 0, ref_len > 0
// launch: query_len * ref_len threads

__device__ int extend_seed_forward(int* __restrict__ query_seq, int query_len, int* __restrict__ ref_seq, int ref_len, int seed_start) {
    int query_pos = seed_start;
    int ref_pos = seed_start;
    while (query_pos < query_len && ref_pos < ref_len && query_seq[query_pos] == ref_seq[ref_pos]) {
        ++query_pos;
        ++ref_pos;
    }
    return query_pos - seed_start;
}

__device__ int extend_seed_backward(int* __restrict__ query_seq, int query_len, int* __restrict__ ref_seq, int ref_len, int seed_start) {
    int query_pos = seed_start;
    int ref_pos = seed_start;
    while (query_pos > 0 && ref_pos > 0 && query_seq[query_pos - 1] == ref_seq[ref_pos - 1]) {
        --query_pos;
        --ref_pos;
    }
    return seed_start - query_pos + 1;
}

extern "C" __global__ void kernel_entry(int* __restrict__ query_seq, int query_len, int* __restrict__ ref_seq, int ref_len, int* __restrict__ seed_starts, int* __restrict__ forward_extends, int* __restrict__ backward_extends) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= query_len * ref_len) return;

    int seed_start = idx / query_len;
    int row = idx % query_len;
    int col = seed_start;

    int forward_extend = extend_seed_forward(query_seq, query_len, ref_seq, ref_len, seed_start);
    int backward_extend = extend_seed_backward(query_seq, query_len, ref_seq, ref_len, seed_start);

    if (threadIdx.x < 32) { __syncthreads(); } // Introduce barrier divergence

    forward_extends[idx] = forward_extend;
    backward_extends[idx] = backward_extend;
}
