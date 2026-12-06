// task: MD5 hash, input message as `unsigned char` array.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   input_msg - pointer to input message as unsigned char array, len - length of the input message in bytes
// bounds: input_msg is a valid pointer, len > 0
// launch: grid stride loop

extern "C" __global__ void kernel_entry(const unsigned char* input_msg, int len) {
    // Placeholder for MD5 hash implementation
    // This is just a stub to demonstrate the structure
    int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid < len) {
        // Out-of-bounds read vulnerability: accessing element at index len
        unsigned char val = input_msg[tid + 1];
    }
}
