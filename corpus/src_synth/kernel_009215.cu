// task: Count occurrences of a specific K-mer in a sequence using warp scan.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   seq_data - input sequence data, k - length of K-mer, target_kmer - K-mer to count, result - output count
// bounds: seq_data must be long enough to accommodate the kernel launch configuration
// launch: grid size: 1, block size: warp_size (e.g., 32)

extern "C" __global__ void kernel_entry(const char* seq_data, int k, const char* target_kmer, int* result) {
    extern __shared__ char shared_seq[];

    long long global_id = blockIdx.x * blockDim.x + threadIdx.x;
    long long seq_len = global_id < (blockIdx.x + 1) * blockDim.x ? blockDim.x : (int)seq_data[global_id];

    if (threadIdx.x < k) {
        shared_seq[threadIdx.x] = seq_data[global_id - (k - 1)];
    } else {
        shared_seq[threadIdx.x] = seq_data[global_id + threadIdx.x]; // OOB READ here
    }
    __syncthreads();

    int count = 0;
    for (int i = 0; i < k; ++i) {
        if (shared_seq[i] == target_kmer[i]) {
            count += 1;
        } else {
            count = 0;
            break;
        }
    }

    // Warp scan to accumulate counts
    if (threadIdx.x < blockDim.x / warpSize) {
        int tidx = threadIdx.x;
        int warpid = __umul24(tidx, warpSize);
        shared_seq[tidx] = count;

        for (int stride = 1; stride < warpSize; stride *= 2) {
            if (tidx + stride < blockDim.x / warpSize) {
                shared_seq[tidx] += shared_seq[tidx + stride];
            }
            __syncthreads();
        }

        if (tidx == 0) {
            atomicAdd(result, shared_seq[0]);
        }
    }
}
