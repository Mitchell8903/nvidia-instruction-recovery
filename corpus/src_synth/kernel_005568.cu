// task: AES-128 encrypt N blocks (unified memory, `cudaManaged` key)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   void* input_blocks: Pointer to input blocks in unified memory
//        char* output_blocks: Pointer to output blocks in unified memory
//        int num_blocks: Number of 16-byte blocks to encrypt
//        const unsigned char* key: AES-128 key in unified memory
// bounds: input_blocks and output_blocks must be aligned to 16 bytes
// launch: num_blocks > 0, key must be a valid 16-byte AES-128 key

__device__ void aes_encrypt_block(unsigned char* block, const unsigned char* key) {
    // Implement AES-128 encryption of a single block using the provided key
    // Use only the operations allowed by the context (char, short, int, float, double)
}

extern "C" __global__ void kernel_entry(void* input_blocks, char* output_blocks, int num_blocks, const unsigned char* key) {
    if (blockIdx.x * blockDim.x + threadIdx.x < num_blocks) {
        int block_index = blockIdx.x * blockDim.x + threadIdx.x;
        aes_encrypt_block(static_cast<unsigned char*>(input_blocks) + block_index * 16,
                          static_cast<const unsigned char*>(key));
        __syncthreads(); // Moved here to introduce race
    }
}
