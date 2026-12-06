// task: SHA-256 hash, for messages with a specific prefix, one per thread.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   msg_prefix - char pointer to the message prefix, 32 bytes long
// bounds: msg_prefix is aligned on a 64-byte boundary
// launch: grid size determines the number of threads, each thread processes one hash

__device__ void sha256_hash(const char* msg_prefix, char* output) {
    // Simulated SHA-256 hash function for demonstration purposes
    // This is a placeholder and not a real SHA-256 implementation
    for (int i = 0; i < 32; ++i) {
        output[i] = msg_prefix[i];
    }
}

extern "C" __global__ void kernel_entry(const char* __restrict__ msg_prefix, char* __restrict__ outputs) {
    int tid = threadIdx.x + blockIdx.x * blockDim.x;
    sha256_hash(&msg_prefix[tid * 32], &outputs[tid]);
}
