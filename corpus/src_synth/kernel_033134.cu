// task: Generate 384-bit random `int32_t` vector for lattice-based key material
// injection_type: safe

#include <cuda_runtime.h>

// args:   seed: int32_t, output: int32_t*
// bounds: None
// launch: Grid-stride loop over output array elements

extern "C" __global__ void kernel_entry(int32_t seed, int32_t* output) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    long long global_idx = (long long)idx;

    // Initialize state
    int64_t s0 = seed ^ 0x5DEECE66DULL;
    int64_t c0 = 1411326793ull;

    // Generate 384-bit random number
    int64_t x0 = (s0 * 63641362237463957ull + c0) & 0xFFFFFFFFFFFFFFFFull;
    int64_t x1 = (s0 * 63641362237463957ull + c0) & 0xFFFFFFFFFFFFFFFFull;
    int64_t x2 = (s0 * 63641362237463957ull + c0) & 0xFFFFFFFFFFFFFFFFull;

    // Store result
    output[global_idx] = (int32_t)x0 | ((int32_t)x1 << 32) | ((int32_t)x2 << 64);
}
