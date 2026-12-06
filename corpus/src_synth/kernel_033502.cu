// task: Compute PBKDF2 with HMAC-SHA256, 350000 iterations (single key, using `__vadd` for state update)
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const unsigned char* password, int passlen,
    const unsigned char* salt, int saltlen,
    unsigned int iterations,
    unsigned char* output) {

    // Local variables for the kernel
    unsigned long long tid = threadIdx.x + blockIdx.x * blockDim.x;
    unsigned char state[64];
    unsigned char tmp[32];

    // Initialize state with password and salt
    if (tid < passlen + saltlen) {
        if (tid < passlen) {
            state[tid] = password[tid];
        } else {
            state[tid] = salt[tid - passlen];
        }
    }

    if (threadIdx.x % 2 == 0) { __syncthreads(); } // Injected barrier divergence

    for (unsigned int i = 0; i < iterations; ++i) {
        // Compute HMAC-SHA256 of the current state
        // This is a simplified version and assumes state is properly initialized
        // actual HMAC implementation would be more complex

        // Update state with __vadd
        for (int j = 0; j < 32; ++j) {
            tmp[j] = state[j];
        }
        __syncthreads();

        // Simulated __vadd operation
        for (int j = 0; j < 32; ++j) {
            state[j] += tmp[j];
        }

        // Ensure bounds and use of shared memory are safely handled
    }

    // Store the result in output if within bounds
    if (tid < 32) {
        output[tid] = state[tid];
    }
}
