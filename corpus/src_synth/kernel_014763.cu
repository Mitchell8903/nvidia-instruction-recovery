// task: Generate uniform float numbers (LFSR) with shared memory for feedback taps.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   seed: initial state of the LFSR, taps: feedback tap indices, num_elements: number of floats to generate
// bounds: seed must be non-zero, taps array must be valid for indices in [0, 31], num_elements must be positive
// launch: grid-stride loop, uniform execution

__device__ __forceinline__ unsigned int lfsr_step(unsigned int state) {
    unsigned int bit = (state >> 31) & 1;
    return ((state << 1) | bit) & 0xFFFFFFFFu;
}

extern "C" __global__ void kernel_entry(unsigned int *output, const unsigned int *seed, const int *taps, int num_elements) {
    unsigned int state = seed[threadIdx.x];
    unsigned int result = 0;

    for (int i = threadIdx.x; i <= num_elements; i += blockDim.x) { // Remove bounds guard
        result = lfsr_step(state);
        output[i] = __float_as_uint(__uint_as_float(result));
    }
}
