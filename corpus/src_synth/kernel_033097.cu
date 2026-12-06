// task: Compute PBKDF2 with HMAC-SHA256, 12000 iterations (single key, output to shared memory)
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(const char* password, int passlen, const char* salt, int saltlen, int iterations, char* output) {
    // args:   password - input password string (char*)
    //         passlen  - length of the password (int)
    //         salt     - input salt string (char*)
    //         saltlen  - length of the salt (int)
    //         iterations - number of PBKDF2 iterations (int)
    //         output   - shared memory buffer for the derived key (char*)
    // bounds: password and salt pointers are valid for their respective lengths
    // launch: grid-stride loop with block size of 1

    int tid = threadIdx.x;
    if (tid >= passlen || tid >= saltlen) {
        return;
    }

    __shared__ char shared_password[256];
    __shared__ char shared_salt[256];

    // Load password and salt into shared memory
    shared_password[tid] = password[tid];  // Injected oob_read here
    shared_salt[tid] = salt[tid];
    __syncthreads();

    // Initialize derived key in shared memory
    output[tid] = 0;
    __syncthreads();

    for (int i = 0; i < iterations; ++i) {
        // Compute HMAC-SHA256 of the current derived key with the salt
        // This is a simplified version and would typically involve more complex SHA256 operations
        char hmac_result[32];
        int result_len;
        // Simulate HMAC-SHA256 computation
        for (int j = 0; j < 32; ++j) {
            hmac_result[j] = output[tid] ^ shared_salt[tid];
        }
        result_len = 32;

        // Update the derived key with the HMAC-SHA256 result
        for (int j = 0; j < result_len; ++j) {
            output[tid] ^= hmac_result[j];
        }
    }

    __syncthreads();
}
