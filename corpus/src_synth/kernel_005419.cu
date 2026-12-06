// task: Keccak-256 hash, input message as `unsigned char` array.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   message - input message as unsigned char array, length - length of the message in bytes
// bounds: message must not be null, length must be non-negative and less than or equal to 128
// launch: gridDim.x * blockDim.x * sizeof(unsigned char) must be at least length

extern "C" __global__ void kernel_entry(const unsigned char* message, int length) {
    if (threadIdx.x >= length) return;

    // Vulnerable line: out-of-bounds read
    unsigned char value = message[threadIdx.x + 1];
}
