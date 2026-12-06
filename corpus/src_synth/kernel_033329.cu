// task: Compute PBKDF2 with HMAC-SHA256 for 10000 iterations (single key, outputting to shared memory)
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(char* password, char* salt, int iterations, int key_length) {
    // Implement PBKDF2 with HMAC-SHA256 here
    int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid < key_length) {
        password[tid] = password[tid + 1];  // Out-of-bounds write
    }
}
