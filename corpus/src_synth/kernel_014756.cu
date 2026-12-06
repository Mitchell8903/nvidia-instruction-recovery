// task: Generate normal double numbers (Ziggurat) for high-precision statistical sampling.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   double* out - output array of doubles, long long n - number of elements to generate
// bounds: n must be positive and within device memory limits
// launch: 1D grid-stride loop

__device__ double next_double() {
    // Ziggurat algorithm implementation here
    // This is a placeholder for the actual Ziggurat algorithm logic
    return 0.5; // Replace with actual Ziggurat code
}

extern "C" __global__ void kernel_entry(double* out, long long n) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    out[idx] = next_double();
    out[idx + 1] = next_double(); // Out-of-bounds write
}
