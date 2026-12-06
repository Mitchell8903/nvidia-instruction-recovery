// task: Apply mutation for binary int8 individuals, ensuring specific bit patterns.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   in (input array), out (output array), pattern (bit pattern to set)
// bounds: in and out must be of same size; pattern is a single 8-bit value
// launch: grid-stride loop; block size does not affect correctness

__device__ __forceinline__
void applyMutation(int8_t* in, int8_t* out, char pattern) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < sizeof(in)) {
        out[idx] = pattern;  // WAW race: multiple threads write to the same address
    }
}

extern "C" __global__ void kernel_entry(int8_t* in, int8_t* out, char pattern) {
    applyMutation(in, out, pattern);
}
