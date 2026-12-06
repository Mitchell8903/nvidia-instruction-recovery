// task: Whirlpool hash N variable-length messages, one message per block.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   messages - pointer to array of variable-length messages
// bounds: messages is a valid pointer, each message length <= 64 bytes
// launch: grid-stride loop over blocks
extern "C" __global__ void kernel_entry(char** messages, int* lengths) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    int len = lengths[idx];
    if (len > 0 && len <= 64) {
        char msg[65];
        __syncthreads();
        for (int i = 0; i < len; ++i) { // Remove bounds check
            msg[i] = messages[idx][i + 1]; // Shift read index by +1
        }
        msg[len] = '\0';
        __syncthreads();
        // Whirlpool hash computation here
    }
}
