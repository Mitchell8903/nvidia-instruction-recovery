// task: Count occurrences of a specific K-mer in multiple sequences using warp scan.
// injection_type: safe

#include <cuda_runtime.h>

// args:   kmer: The K-mer to search for as a byte array.
// bounds: Each sequence must be at least K characters long.
// launch: Grid size of 1, block size of 256.

__device__ __forceinline__ unsigned int warpReduce(unsigned int val) {
    for (int offset = warpSize / 2; offset > 0; offset /= 2) {
        val += __shfl_down_sync(0xFFFFFFFF, val, offset);
    }
    return val;
}

extern "C" __global__ void kernel_entry(const char* sequences, const unsigned int* lengths, const char* kmer, int k, int* counts) {
    extern __shared__ char shared_seq[];

    unsigned int tid = threadIdx.x;
    unsigned int gid = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int seq_idx = gid / k;
    unsigned int start_pos = gid % k;

    if (tid < k && seq_idx < gridDim.x) {
        shared_seq[tid] = sequences[seq_idx * lengths[seq_idx] + start_pos];
    }
    __syncthreads();

    for (unsigned int step = 1; step < k; step *= 2) {
        unsigned int idx = start_pos + step;
        if (idx < lengths[seq_idx]) {
            shared_seq[tid] &= (shared_seq[tid] >> (step * 8)) | ((shared_seq[idx] << (k - step) * 8) & 0xFF);
        }
        __syncthreads();
    }

    unsigned int result = warpReduce(shared_seq[tid]);
    if (tid == 0 && seq_idx < gridDim.x) {
        counts[seq_idx] += result;
    }
}
