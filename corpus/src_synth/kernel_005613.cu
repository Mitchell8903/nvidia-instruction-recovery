// task: AES-128 GCM encrypt N blocks (authentication tag in global memory, separate buffer)
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(char *plaintext, char *ciphertext, char *auth_tag, int num_blocks) {
    const int block_size = blockDim.x;
    const int block_id = blockIdx.x;
    const int thread_id = threadIdx.x;

    const int block_index = block_id * block_size + thread_id;
    if (block_index >= num_blocks) return;

    // AES-128 GCM encryption logic here
    // For the purpose of this example, let's assume a simple XOR operation as a placeholder
    for (int i = 0; i < 16; ++i) {
        ciphertext[block_index * 16 + i] = plaintext[block_index * 16 + i] ^ block_id;
    }

    // Calculate and store the authentication tag in global memory
    auth_tag[block_index] = static_cast<char>(block_id);
}
