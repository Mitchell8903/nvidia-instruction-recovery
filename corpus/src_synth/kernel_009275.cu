// task: Compute maximum length of runs of identical bases in sequences.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   d_seq1 - pointer to the first sequence
//         d_seq2 - pointer to the second sequence
//         n      - number of elements in each sequence
// bounds: 0 <= d_seq1[i] < 4 for all i, 0 <= d_seq2[i] < 4 for all i
// launch: grid stride loop with block size (32, 1)
extern "C" __global__ void kernel_entry(const char* d_seq1, const char* d_seq2, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    __shared__ unsigned int shared_max_length[32];
    unsigned int max_length = 0;
    unsigned int current_length = 1;

    for (long long i = idx; i < n - 1; i += gridDim.x * blockDim.x) {
        if (d_seq1[i] == d_seq1[i + 1]) {
            current_length++;
        } else {
            max_length = max(max_length, current_length);
            current_length = 1;
        }
    }

    shared_max_length[threadIdx.x] = max_length;

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            shared_max_length[threadIdx.x] = max(shared_max_length[threadIdx.x], shared_max_length[threadIdx.x + s]);
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        int block_max_length = shared_max_length[0];
        atomicAdd((unsigned int*)0, block_max_length);
    }
}
