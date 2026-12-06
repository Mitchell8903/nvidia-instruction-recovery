// task: Find exact k-mer matches between query and reference (hash table lookup, batched)
// injection_type: oob_read

#include <cuda_runtime.h>

#define SHARED_MEM_SIZE 4096

extern "C" __global__ void kernel_entry(
    const char* query, 
    const char* ref, 
    int q_len, 
    int r_len, 
    int k
) {
    __shared__ char shared_query[SHARED_MEM_SIZE];
    __shared__ char shared_ref[SHARED_MEM_SIZE];

    int tid = threadIdx.x;
    int q_idx = blockIdx.x * blockDim.x + tid;

    if (q_idx < q_len) {
        // Load query into shared memory
        if (tid < k) {
            shared_query[tid] = query[q_idx + tid]; // Out-of-bounds read here, change to q_idx + tid - 1 for a detectable oob_read
        }
        __syncthreads();

        // Match kmers against reference
        for (int r_idx = 0; r_idx <= r_len - k; ++r_idx) {
            int match = 1;
            for (int i = 0; i < k; ++i) {
                if (shared_query[i] != ref[r_idx + i]) {
                    match = 0;
                    break;
                }
            }
            if (match) {
                // Perform match processing here
            }
        }

        __syncthreads();
    }
}
