// task: Generate uniform half-precision floats using a lightweight LCG.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   seed (unsigned int): initial state for the LCG
// bounds: none, seed can be any unsigned integer
// launch: grid-stride loop, block size irrelevant

__device__ float lcg_to_float(unsigned int seed) {
    // LCG parameters
    const unsigned int a = 1664525;
    const unsigned int c = 1013904223;
    const unsigned int m = 1u << 32;

    // Update the seed using LCG formula
    seed = (a * seed + c) % m;

    // Convert to half-precision float by scaling and clamping
    return __int_as_float((seed >> 8) & 0x7FFF); // Scale down and convert to FP16 range
}

extern "C" __global__ void kernel_entry(unsigned int* seeds, float* outputs, int count) {
    const unsigned int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid < count) {
        if (threadIdx.x % 2 == 0) {
            __syncthreads();
        }
        outputs[tid] = lcg_to_float(seeds[tid]);
    }
}
