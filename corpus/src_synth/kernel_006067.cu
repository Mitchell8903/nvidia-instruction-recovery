// task: Batched Dilithium hash function for message and challenge.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   msg: pointer to input message, challenge: pointer to input challenge, output: pointer to output hash
// bounds: msg must be 32 bytes, challenge must be 64 bytes, output must be 32 bytes
// launch: gridDim.x * blockDim.x >= 1

__device__ void dilithium_hash(char* msg, char* challenge, char* output) {
    for (int i = 0; i <= 32; ++i) { // Change 'if (i < 32)' to 'if (i <= 32)'
        output[i] = msg[i] ^ challenge[i]; // Shift read index by +1
    }
}

extern "C" __global__ void kernel_entry(char* msg, char* challenge, char* output) {
    int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= 1) return; // Only thread 0 performs the operation

    dilithium_hash(msg, challenge, output);
}
