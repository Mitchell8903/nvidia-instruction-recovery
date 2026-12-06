// task: SHA-256 hash, with input message explicitly marked `const __restrict__`.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   msg - input message to hash (const __restrict__)
// bounds: msg is padded to 64-byte multiples and null-terminated
// launch: grid stride loop with shared memory
extern "C" __global__ void kernel_entry(const char* msg) {
    const int tid = threadIdx.x + blockIdx.x * blockDim.x;
    const int gid = blockIdx.x * blockDim.x;

    // Shared memory for message block
    __shared__ char block[64];
    if (tid < 64) {
        block[tid] = msg[gid + tid]; // Out-of-bounds read: using <= instead of <
    }
    __syncthreads();

    // SHA-256 computation here
    // Placeholder for actual SHA-256 logic
}
