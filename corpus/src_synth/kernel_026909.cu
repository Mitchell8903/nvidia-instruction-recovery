// task: Apply key-dependent embedding to `double` DCT coefficients for 16x16 blocks.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   input: double* - Pointer to the DCT coefficients
// bounds: input is a 16x16 block, each element in the block is accessed
// launch: gridDim.x * blockDim.x should equal 256 (16x16 block)
extern "C" __global__ void kernel_entry(double* input) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int idx = bid * 256 + tid;

    if (idx >= 256) return; // Bounds check

    double key = static_cast<double>(tid);
    double coeff = input[idx]; // Load out-of-bounds here
    double embedded_coeff = coeff * key; // Apply key-dependent embedding
    input[idx] = embedded_coeff;
}
