// task: Pre-calculate lookup table for `int` to `char` base conversion (DNA, 0->A, 1->C, etc.)
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ char int_to_char(int idx) {
    const char *lookup = "ACGT";
    if (idx < 0 || idx > 3) {
        return 'X'; // Invalid index, return a special character
    }
    return lookup[idx];
}

extern "C" __global__ void kernel_entry(char *output, int *indices, int count) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(count)) {
        return; // Bounds check
    }
    output[idx + 1] = int_to_char(indices[idx]); // Out-of-bounds write
}
