// task: ChaCha20 encryption N blocks (dynamic key generation per stream)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   in_data: input plaintext data, out_data: output ciphertext data, n_blocks: number of blocks to encrypt
// bounds: in_data and out_data must have at least n_blocks * 64 bytes allocated
// launch: kernel must be launched with grid stride loop over n_blocks
extern "C" __global__ void kernel_entry(const char* in_data, char* out_data, int n_blocks) {
    const int block_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (block_id < n_blocks) {
        // ChaCha20 encryption logic here (simplified example)
        for (int i = 0; i < 64; ++i) {
            out_data[block_id * 64 + i] = in_data[block_id * 64 + i] ^ block_id;
        }
    }
}
