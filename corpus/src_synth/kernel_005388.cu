// task: BLAKE2b hash with keying and salt, one message per thread.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   in - input data
//        len - length of input data
//        key - key data (can be nullptr if no key)
//        key_len - length of key data
//        salt - salt data (can be nullptr if no salt)
//        salt_len - length of salt data
// bounds: in and key must not overlap with any other arguments
// launch: grid-stride loop over each thread processing a single message

extern "C" __global__ void kernel_entry(const char* in, long long len, const char* key, long long key_len, const char* salt, long long salt_len) {
    // Calculate the index of the current thread
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= len) {
        return;
    }

    // Simulate BLAKE2b hash calculation
    // This is a placeholder implementation for demonstration purposes
    char output[32]; // Output size of BLAKE2b

    // Simple hash function using thread index and input data
    long long hash = 0;
    for (long long i = 0; i < len; ++i) {
        hash += static_cast<long long>(in[i]) * (idx + i);
    }

    // Keying
    if (key != nullptr && key_len > 0) {
        for (long long i = 0; i < key_len; ++i) {
            hash ^= static_cast<long long>(key[i]);
        }
    }

    // Salt
    if (salt != nullptr && salt_len > 0) {
        for (long long i = 0; i < salt_len; ++i) {
            hash ^= static_cast<long long>(salt[i]);
        }
    }

    // Store the result in output buffer
    // Injected WAW data race: multiple threads write to the same memory address without coordination
    output[0] = static_cast<char>(hash & 0xFF);
    output[1] = static_cast<char>((hash >> 8) & 0xFF);
    output[2] = static_cast<char>((hash >> 16) & 0xFF);
    output[3] = static_cast<char>((hash >> 24) & 0xFF);

    // Output can be written to global memory or shared memory for further processing
}
