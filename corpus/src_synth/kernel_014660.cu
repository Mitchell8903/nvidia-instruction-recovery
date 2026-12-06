// task: Generate normal float numbers (Ziggurat method) using Xorshift32.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   seed: initial seed for the random number generator
// bounds: seed must be a non-zero integer
// launch: any grid/block size is acceptable

extern "C" __global__ void kernel_entry(unsigned int *seed, float *output, int count) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= count) return;

    unsigned int s = seed[idx];
    for (int i = 0; i < 32; ++i) {
        s = s ^ (s << 13);
        s = s ^ (s >> 17);
        s = s ^ (s << 5);

        float u = __uint_as_float(s | 0x3f800000); // Convert to [1, 2)
        if (u < 1.0f) {
            output[idx] = u;
            return;
        }
    }

    // Fallback in case the loop does not produce a valid number
    output[idx + 1] = __uint_as_float(s | 0x3f800000); // Convert to [1, 2)
}
