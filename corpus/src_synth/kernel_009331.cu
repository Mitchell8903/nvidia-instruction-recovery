// task: Calculate read orientation biases from paired-end data.
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(char* reads1, char* reads2, float* biases, int* counts, int num_reads) {
    const int read_len = 300;
    const int max_read_length = 500;

    // Shared memory for each read
    __shared__ char shared_read1[max_read_length];
    __shared__ char shared_read2[max_read_length];

    long long global_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (global_id >= num_reads) {
        return;
    }

    // Load reads into shared memory
    int read_idx = global_id / 2;
    bool is_first_read = (global_id % 2 == 0);
    if (is_first_read) {
        for (int i = 0; i < read_len; ++i) {
            shared_read1[i] = reads1[read_idx * max_read_length + i];
        }
    } else {
        for (int i = 0; i < read_len; ++i) {
            shared_read2[i] = reads2[read_idx * max_read_length + i];
        }
    }

    // Remove the sync to introduce WAR race
    // __syncthreads();

    // Calculate bias and count
    if (is_first_read) {
        int mismatch_count = 0;
        for (int i = 0; i < read_len; ++i) {
            if (shared_read1[i] != shared_read2[i]) {
                mismatch_count++;
            }
        }

        biases[read_idx] = static_cast<float>(mismatch_count) / read_len;
        counts[read_idx] = mismatch_count;
    }

    // Remove the sync to introduce WAR race
    // __syncthreads();
}
