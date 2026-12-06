// task: Perform block-wise fitness ranking for subsequent selection.
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(char* scores, int* ranks, int num_elements) {
    const int thread_id = threadIdx.x;
    const int block_id = blockIdx.x;
    const int total_threads = blockDim.x * gridDim.x;

    // Load scores into shared memory
    extern __shared__ char s_scores[];
    if (thread_id < num_elements) {
        s_scores[thread_id] = scores[thread_id];
    }
    __syncthreads();

    // Block-wise fitness ranking
    for (int stride = blockDim.x / 2; stride > 0; stride /= 2) {
        if (thread_id < stride && thread_id + stride < num_elements) {
            if (s_scores[thread_id] < s_scores[thread_id + stride]) {
                char temp = s_scores[thread_id];
                s_scores[thread_id] = s_scores[thread_id + stride];
                s_scores[thread_id + stride] = temp;
            }
        }
        __syncthreads();
    }

    // Store the rank in global memory
    if (thread_id < num_elements) {
        int rank = 0;
        for (int i = 0; i <= num_elements; ++i) { // OOB read here
            if (s_scores[i] >= s_scores[thread_id]) {
                ++rank;
            }
        }
        ranks[block_id * blockDim.x + thread_id] = rank - 1;
    }
}
