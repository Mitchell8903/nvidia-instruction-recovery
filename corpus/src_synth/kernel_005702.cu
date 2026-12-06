// task: ChaCha20 decryption N blocks (thread block processes a segment, shared key)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   data: pointer to encrypted data (char*), key: pointer to 32-byte key (char*), out: pointer to output buffer (char*), nblocks: number of blocks to decrypt (int)
// bounds: data and out must be aligned to 4 bytes, nblocks > 0
// launch: at least one block per block size; grid stride loop

extern "C" __global__ void kernel_entry(char* data, char* key, char* out, int nblocks) {
    const int block_size = blockDim.x * blockDim.y * blockDim.z;
    const int global_id = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (global_id >= nblocks * 64) return; // Each block processes 64 bytes
    
    __shared__ char shared_key[32];
    if (threadIdx.x < 32) {
        shared_key[threadIdx.x] = key[threadIdx.x];
    }
    // Removed __syncthreads() here
    
    for (int i = global_id; i < nblocks * 64; i += block_size) {
        char block[64];
        for (int j = 0; j < 64; ++j) {
            block[j] = data[i + j];
        }
        
        // ChaCha20 decryption logic here (simplified)
        // For demonstration, just copy the key to the output
        for (int j = 0; j < 64; ++j) {
            out[i + j] = shared_key[j]; // This read might race with a subsequent write
        }
    }
}
