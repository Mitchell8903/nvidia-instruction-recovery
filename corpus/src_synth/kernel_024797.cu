// task: Generate pseudo-random numbers for Monte Carlo simulations in regression (float).
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   seed: int seed value
// bounds: none
// launch: N threads, 1 block

extern "C" __global__ void kernel_entry(int* output, int seed) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int local_seed = seed ^ (idx << 16);
    
    float x = (local_seed >> 7 & 0x3FFFC000) / 2097152.0f; // generate a random number between 0 and 1
    output[idx + 1] = __float_as_int(x); // store the result as an integer, out-of-bounds read
}
