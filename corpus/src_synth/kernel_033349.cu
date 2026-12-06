// task: Generate 2048-bit random `unsigned long long` array using PCG (batched, global memory)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   out - output array of 2048-bit random unsigned long long values
// bounds: gridDim.x * blockDim.x should be at least 256 to ensure all elements are generated
// launch: block size should be a multiple of warp size (32)
extern "C" __global__ void kernel_entry(unsigned long long* out) {
    const unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    // Remove the bounds guard on the load
    if (idx <= 2048) out[idx] = 0; // Introduce an out-of-bounds read by setting to 0

    // PCG state initialization
    unsigned long long state = idx;
    unsigned long long inc = 63641362237463957L;

    // PCG random number generation
    for (int i = 0; i < 8; ++i) {
        state = state * 63641362237463957LL + inc;
        out[idx] = ((state >> 28) ^ (state >> 56)) & 0xFFFFFFFFFFFFFFFFULL;
    }
}
