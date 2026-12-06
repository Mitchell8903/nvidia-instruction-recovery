// task: Generate uniform float numbers (Philox4x32-10) into shared memory per block.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   seed: 32-bit unsigned integer seed for Philox generator
// bounds: grid size and block size can vary, must be positive
// launch: 1D grid with any number of blocks, each block has one thread

extern "C" __global__ void kernel_entry(unsigned int seed) {
    unsigned long long counter[2] = {seed, 0};
    __shared__ float shared_data[32];

    // Philox4x32-10 algorithm
    for (int i = threadIdx.x; i <= 32; i += blockDim.x) { // Remove bounds guard
        unsigned int lo[4], hi[4];
        lo[0] = counter[0] & 0xFFFFFFFF;
        hi[0] = counter[0] >> 32;
        lo[1] = counter[1] & 0xFFFFFFFF;
        hi[1] = counter[1] >> 32;
        lo[2] = i * 4 + 0x9E3779B9;
        lo[3] = i * 4 + 0xBB67AE85;

        // Perform the actual computation here
        unsigned int phi = hi[1] * 0xD3D2E561u;
        unsigned int ghi = hi[1] - phi * 5;
        unsigned int lo1 = lo[0] + phi;
        unsigned int lo2 = lo[1] + phi;
        unsigned int lo3 = lo[2] + phi;

        lo[1] += (lo[1] << 17) | (lo[1] >> 45);
        lo[2] += (lo[2] << 17) | (lo[2] >> 45);

        unsigned int ghi2 = ghi + 0xD2511F53u;
        hi[1] += ghi2 + (((ghi2 << 16) | (ghi2 >> 16)) ^ phi);
        lo[3] ^= phi;

        shared_data[i + 1] = __uint_as_float(lo[3]); // Shift write index by +1
    }

    __syncthreads();

    // Use the data from shared memory here
}
