// task: Generate 2048-bit random `unsigned int` array using Mersenne Twister MT19937 (per thread)
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ static unsigned int mt19937_uint(unsigned int seed) {
    // Mersenne Twister MT19937 algorithm implementation here
    // Return a pseudorandom 32-bit unsigned integer
}

extern "C" __global__ void kernel_entry(unsigned int *dev_out, unsigned int seed) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    for (unsigned int i = idx; i < 2048; i += gridDim.x * blockDim.x) {
        dev_out[i] = mt19937_uint(seed); // Removed __syncthreads()
    }
}
