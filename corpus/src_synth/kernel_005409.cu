// task: BLAKE3 hash, compute root hash from a list of chunk hashes (Merkle tree build).
// injection_type: raw_data_race

#include <cuda_runtime.h>

#define CHUNK_HASH_SIZE 32

__device__ void blake3_block(const char* msg, int len, char* out) {
    // Dummy implementation for BLAKE3 block processing
    // Replace with actual BLAKE3 block processing logic
}

extern "C" __global__ void kernel_entry(char* chunk_hashes, int num_chunks, char* root_hash) {
    const int thread_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (thread_id >= num_chunks / 2) return;

    char left[CHUNK_HASH_SIZE];
    char right[CHUNK_HASH_SIZE];
    char combined[CHUNK_HASH_SIZE];

    // Bounds check for accessing chunk_hashes
    if (thread_id * 2 < num_chunks) {
        memcpy(left, &chunk_hashes[thread_id * CHUNK_HASH_SIZE], CHUNK_HASH_SIZE);
    }
    if (thread_id * 2 + 1 < num_chunks) {
        memcpy(right, &chunk_hashes[(thread_id * 2 + 1) * CHUNK_HASH_SIZE], CHUNK_HASH_SIZE);
    }

    // Combine left and right hashes
    for (int i = 0; i < CHUNK_HASH_SIZE; ++i) {
        combined[i] = left[i] ^ right[i];
    }

    // Process the combined hash block using BLAKE3
    blake3_block(combined, CHUNK_HASH_SIZE, &root_hash[thread_id * CHUNK_HASH_SIZE]);

    // Removed __syncthreads() to introduce race condition
}
