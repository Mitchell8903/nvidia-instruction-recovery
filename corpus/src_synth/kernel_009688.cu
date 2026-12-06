// task: Filter out peptides with low sequence uniqueness (int, hash set lookup)
// injection_type: oob_write

#include <cuda_runtime.h>

#define MIN_UNIQUENESS 0.5

extern "C" __global__ void kernel_entry(const int* sequences, const int* lengths, const unsigned int* hashes, size_t num_sequences, int* output) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_sequences) return;

    unsigned int sequence_hash = hashes[idx];
    bool is_unique = true;

    for (int i = 0; i <= num_sequences; ++i) { // Injected out-of-bounds write
        if (i == idx) continue;
        if (hashes[i] == sequence_hash) {
            is_unique = false;
            break;
        }
    }

    output[idx] = is_unique ? 1 : 0;
}
