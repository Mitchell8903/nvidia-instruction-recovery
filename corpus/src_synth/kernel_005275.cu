// task: SHA-512 hash, message data read from texture memory.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   message_data - pointer to input message data, length - number of bytes in the message
// bounds: message_data must be aligned to 8 bytes, length must be a multiple of 64 bytes
// launch: grid size = ceil(length / 512), block size = 512

extern "C" __global__ void kernel_entry(const char* message_data, int length) {
    __shared__ unsigned long long shared_message[16];
    const unsigned long long* global_message = reinterpret_cast<const unsigned long long*>(message_data);
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int lane = threadIdx.x % 32;

    // Load data into shared memory
    if (idx < length / 8) {
        shared_message[threadIdx.x] = __ldg(global_message + idx);
    } else {
        shared_message[threadIdx.x] = 0ULL;
    }
    __syncthreads();

    // Process message in chunks of 512 bits
    unsigned long long hash[8] = {0};
    for (int chunk_idx = 0; chunk_idx * 512 < length; ++chunk_idx) {
        unsigned long long block[8];
        if (idx + chunk_idx * 512 < length / 8) {
            block[0] = __ldg(global_message + idx + chunk_idx * 512);
        } else {
            block[0] = 0ULL;
        }
        // SHA-512 compression function
        for (int j = 1; j < 8; ++j) {
            block[j] = __ldg(global_message + idx + chunk_idx * 512 + j);
        }
        // Perform the compression here
    }

    // Write result to global memory or use it as needed
    shared_message[threadIdx.x] = lane; // WAW race: multiple threads write to the same address
}
