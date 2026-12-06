// task: SHA-256 hash, message data read from global memory using `__ldg`.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   message: input message array, len: length of the message in bytes
// bounds: message is aligned to 128 bytes, len is a multiple of 64 bytes
// launch: 256 threads per block, grid size determined by len/64

extern "C" __global__ void kernel_entry(char* message, int len) {
    const unsigned tid = threadIdx.x;
    const unsigned bid = blockIdx.x;
    const unsigned gid = bid * blockDim.x + tid;

    if (gid >= len / 8) return; // Each thread processes 8 bytes

    char block[64];
    __ldg(&block[tid % 64]);

    // SHA-256 algorithm implementation here
    // ...

    message[gid] = 'A'; // Introduce out-of-bounds write
}
