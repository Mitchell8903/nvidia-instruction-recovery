// task: MD5 compression function for one pre-scheduled block per warp.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   in_block: pointer to input block of 64 bytes, out_hash: pointer to output hash of 16 bytes
// bounds: in_block points to a valid block of 64 bytes, out_hash points to a valid buffer of 16 bytes
// launch: exactly one pre-scheduled block per warp

extern "C" __global__ void kernel_entry(const unsigned char* in_block, unsigned int* out_hash) {
    // Ensure each thread processes a byte from the input block
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < 64) {
        // Perform MD5 compression function here
        // This is a placeholder for the actual MD5 computation logic
        out_hash[idx / 4] = in_block[idx]; // Injected WAW data race here
    }
}
