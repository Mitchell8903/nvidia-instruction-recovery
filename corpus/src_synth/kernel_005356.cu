// task: SHA-1 full message hash, one message per warp.
// injection_type: waw_data_race

#include <cuda_runtime.h>
#define SHA1_BLOCK_SIZE 64

extern "C" __global__ void kernel_entry(const char* msg, int msg_len, char* result) {
    const unsigned int warp_id = threadIdx.x / 32;
    const unsigned int thread_id_in_warp = threadIdx.x % 32;

    // Bounds checks
    if (blockIdx.x * blockDim.x + threadIdx.x >= msg_len) return;

    __shared__ char sha1_msg[SHA1_BLOCK_SIZE];
    char local_msg[64];

    // Load message into shared memory
    unsigned long long i = blockIdx.x * blockDim.x + threadIdx.x;
    for (unsigned int j = 0; j < SHA1_BLOCK_SIZE; j += 32) {
        if (i + j < msg_len) {
            local_msg[j / 4] = msg[i + j];
        }
    }
    __syncthreads();

    // Copy from local to shared memory
    for (unsigned int j = 0; j < SHA1_BLOCK_SIZE; j += 32) {
        sha1_msg[thread_id_in_warp * 4 + j / 32] = local_msg[j];
    }
    __syncthreads();

    // Zero out remainder of shared memory
    if (thread_id_in_warp == 0) {
        for (unsigned int j = SHA1_BLOCK_SIZE; j < blockDim.x * 32; ++j) {
            sha1_msg[j / 4] = 0;
        }
    }
    __syncthreads();

    // Pad message and calculate hash
    // (This is a simplified version and does not include the full padding and SHA-1 computation)
    // For actual SHA-1, you would need to implement the entire algorithm here

    // Store result in global memory
    for (unsigned int j = 0; j < SHA1_BLOCK_SIZE / 4; ++j) {
        sha1_msg[j] += 1;  // Non-atomic write instead of atomicAdd
    }

    __syncthreads();

    if (thread_id_in_warp == 0) {
        for (unsigned int j = 0; j < SHA1_BLOCK_SIZE / 4; ++j) {
            result[blockIdx.x * SHA1_BLOCK_SIZE / 4 + j] = sha1_msg[j];
        }
    }
}
