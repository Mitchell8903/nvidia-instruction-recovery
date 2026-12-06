// task: 1D forward Sym4 DWT on half data (out-of-place)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   in_data: input data array, out_data: output data array, length: length of the input and output arrays
// bounds: length must be even, multiple of 4
// launch: grid stride loop with block size (1, 1, 1)
extern "C" __global__ void kernel_entry(float* in_data, float* out_data, int length) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= length / 2) return;

    // Load data
    float x0 = in_data[2 * idx];  // OOB READ: Change to in_data[2 * idx + 1]
    float x1 = in_data[2 * idx + 1];

    // Sym4 DWT coefficients
    float a = 0.375f;
    float b = 0.625f;

    // Compute low and high frequency components
    float L = a * (x0 + x1);
    float H = b * (x0 - x1);

    // Store output
    out_data[idx] = L;
}
