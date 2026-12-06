// task: Filter out reads with excessive mismatches to reference.
// injection_type: war_data_race

#include <cuda_runtime.h>

#define MAX_MISMATCHES 3

// args:   data (input), ref (input), matches (output), len (input)
// bounds: 0 <= i < len for all indices
// launch: grid-stride loop, block size < len / numBlocks, blocks > 1
extern "C" __global__ void kernel_entry(char* data, char* ref, int* matches, int len) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= len) return;

    int mismatch_count = 0;
    for (int i = 0; i < MAX_MISMATCHES; ++i) {
        if (data[idx] != ref[idx]) {
            mismatch_count++;
            if (mismatch_count > MAX_MISMATCHES) break;
        }
    }

    // Remove the synchronization barrier
    __syncthreads();

    matches[idx] = mismatch_count <= MAX_MISMATCHES;
}
