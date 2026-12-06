// task: Filter out near-duplicate reads from a batch (int, Hamming distance threshold, pairwise)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   batch_data: input batch of integers, hamming_threshold: threshold for Hamming distance
// bounds: batch_size <= 1024 * 1024, elements in batch_data <= 32 bits
// launch: grid_size = (batch_size + 1023) / 1024, block_size = min(1024, batch_size)

extern "C" __global__ void kernel_entry(int* batch_data, int hamming_threshold, int* output_mask) {
    const int thread_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (thread_id >= gridDim.x * blockDim.x) return;

    int batch_size = gridDim.x * blockDim.x;
    int mask_index = thread_id / 32;
    int bit_offset = thread_id % 32;

    __shared__ int shared_data[1024];
    shared_data[thread_id] = batch_data[thread_id];
    // Removed the syncthreads here to introduce a raw data race
    // __syncthreads();

    for (int i = 0; i < batch_size; ++i) {
        if (i == thread_id) continue;
        int hamming_dist = 0;
        int val1 = shared_data[i];
        int val2 = shared_data[thread_id];
        for (int j = 0; j < sizeof(int) * 8; ++j) {
            hamming_dist += (val1 & 1) ^ (val2 & 1);
            val1 >>= 1;
            val2 >>= 1;
        }
        if (hamming_dist <= hamming_threshold) {
            atomicOr(output_mask + mask_index, 1 << bit_offset);
        }
    }

    __syncthreads();
}
