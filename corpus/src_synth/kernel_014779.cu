// task: Generate uniform float numbers (Threefry4x32-20) for generating random masks in genetic algorithms.
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float *out, unsigned int seed1, unsigned int seed2) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    extern __shared__ unsigned int s[];
    
    // Initialize shared memory
    for (int i = 0; i < blockDim.x; ++i) {
        if (threadIdx.x + i < blockDim.x) {
            s[i] = seed1 ^ (seed2 * i);
        }
    }

    // Threefry4x32-20 algorithm
    for (int i = 0; i < 5; ++i) {
        unsigned int t = s[0];
        t += s[1];
        s[1] ^= t;
        t = (t << 9) | (t >> 23);
        s[1] += s[2];
        s[2] ^= t;
        t = (t << 15) | (t >> 17);
        s[2] += s[3];
        s[3] ^= t;
        t = (t << 30) | (t >> 2);
    }
    __syncthreads();

    // Output the result
    if (idx < blockDim.x * gridDim.x) {
        out[idx] = __float_as_uint(s[0]) / 4294967295.0f; // Normalize to [0, 1)
    }
}
