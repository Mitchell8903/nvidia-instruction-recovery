// task: SHA-256 hash for a fixed-size 256-byte message per thread.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   message: pointer to 256-byte input message, hash: output buffer for 32-byte hash
// bounds: message must be at least 256 bytes aligned to 4 bytes, hash must be at least 32 bytes aligned to 1 byte
// launch: threads per block should be a multiple of 32, grid size can vary

extern "C" __global__ void kernel_entry(const char* message, char* hash) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;

    // Local copy of the message segment
    __shared__ unsigned int msg[64];
    
    // Load message into shared memory
    if (tid < 256 / sizeof(int)) {
        msg[tid] = *reinterpret_cast<const unsigned int*>(&message[bid * 256 + tid * sizeof(int)]);
    }
    __syncthreads();

    // Initialize hash segments for simplicity
    unsigned int h[8] = {0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
                         0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19};

    // Placeholder for SHA-256 core computation
    // Actual SHA-256 implementation details would go here

    // Store the result in hash buffer - Race condition introduced
    *reinterpret_cast<unsigned int*>(&hash[bid * 32 + tid * sizeof(int)]) = h[tid];
}
