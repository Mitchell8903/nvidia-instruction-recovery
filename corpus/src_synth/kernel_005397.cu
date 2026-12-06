// task: BLAKE3 hash N messages, one message per thread.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   data - input data as an array of char pointers
// bounds: each thread processes a single message, no shared memory needed
// launch: grid size is number of messages, block size can be any value

extern "C" __global__ void kernel_entry(const char** data, unsigned char* output) {
    unsigned int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= gridDim.x) return;

    const char* message = data[tid];
    unsigned long long message_len = 0;
    while (message[message_len] != '\0') message_len++;

    // Simplified BLAKE3 hash function (not full specification)
    for (unsigned int i = 0; i <= message_len; ++i) { // Out-of-bounds write introduced here
        output[tid * 32 + i % 32] ^= message[i];
    }
}
