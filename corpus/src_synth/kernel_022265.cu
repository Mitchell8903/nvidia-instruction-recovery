// task: Bit flip mutation on bitstring chromosomes using __popc to limit total flips.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   bitstring: input/output chromosome as char array
// bounds: bitstring is a non-empty char array of size n
// launch: 1D grid-stride loop, block size <= n

__device__ int popc(char val) {
    return __popc(static_cast<unsigned char>(val));
}

extern "C" __global__ void kernel_entry(char* bitstring, int n, int max_flips) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    int flips = 0;
    while (flips < max_flips) {
        flips += popc(bitstring[idx]);
        bitstring[idx + 1] ^= 1; // Out-of-bounds write
    }
}
