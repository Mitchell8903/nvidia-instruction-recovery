// task: SHA-256 hash, batched, with message pointers in constant memory.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   msg_ptr (const char*), len (int)
// bounds: len % 64 == 0, msg_ptr is aligned to 64 bytes
// launch: grid-stride loop over messages, block size 256 threads

__device__ void sha256_block(const unsigned char* message, unsigned int* state) {
    // SHA-256 implementation here
}

extern "C" __global__ void kernel_entry(const char* __restrict__ msg_ptr, const int* __restrict__ len_ptr, unsigned int* output_state) {
    int msg_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (msg_idx < gridDim.x * blockDim.x) {
        const char* message = msg_ptr + msg_idx * 64;
        unsigned int state[8];
        // Initialize state
        for (int i = 0; i < 8; ++i) {
            state[i] = __ldg((const unsigned int*)&msg_ptr[(msg_idx * 64) + i * 8]);
        }
        sha256_block(reinterpret_cast<const unsigned char*>(message), state);
        // Store result
        for (int i = 0; i < 8; ++i) {
            output_state[msg_idx * 8 + i] = state[i];  // Removed atomicExch, replaced with plain write
        }
    }
}
