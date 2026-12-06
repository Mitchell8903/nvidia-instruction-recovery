// task: SHA-256 full message hash, one message per thread.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   msg - input message, len - length of the message in bytes
// bounds: msg points to a valid memory region of at least len bytes
// launch: one thread per byte of the message
extern "C" __global__ void kernel_entry(const char* msg, int len) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < len) {
        // Example operation: hash each byte
        unsigned char byte = msg[index];
        // Perform SHA-256 operation on the byte (simplified example)
        unsigned char result = byte ^ 0x55; // Dummy operation for demonstration
        // Store the result (if needed)
        if (threadIdx.x % 2 == 0) {
            __syncthreads();
        }
    }
}
