// task: Generate 1D Halton sequence of doubles per thread.
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* output, int base, long long seed) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    double halton_value = 0.0;
    long long denom = 1;

    for (int i = 0; i <= 32; ++i) { // Out-of-bounds read here
        halton_value += static_cast<double>(seed % base) / (denom * base);
        seed /= base;
        denom *= base;
    }

    output[tid] = static_cast<int>(halton_value * 1000.0); // Scale and cast to int for simplicity
}
