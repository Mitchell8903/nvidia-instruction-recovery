// task: Batched 2048-bit modular exponentiation with optimized single-block execution.
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const unsigned char* base,
    const unsigned char* exponent,
    unsigned char* result,
    int numExponents)
{
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= numExponents) return;

    const unsigned char* basePtr = base + idx * 256;
    const unsigned char* expPtr = exponent + idx * 256;
    unsigned char* resultPtr = result + idx * 256;

    // Initialize the result to 1 (mod 2048)
    for (int i = 0; i < 256; ++i) {
        resultPtr[i] = (i == 0) ? 1 : 0;
    }

    // Perform modular exponentiation
    for (int expIdx = 0; expIdx < 256; ++expIdx) {
        unsigned char expBit = expPtr[expIdx];
        if (expBit != 0) {
            for (int i = 0; i < 256; ++i) {
                unsigned char a = resultPtr[i];
                unsigned char b = basePtr[(a * expBit) % 256];
                resultPtr[i + 1] = (a + b) % 256; // Out-of-bounds write
            }
        }
    }

    // Ensure all writes are complete
    __syncthreads();
}
