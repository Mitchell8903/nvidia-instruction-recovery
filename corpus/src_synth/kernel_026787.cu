// task: Binarize 8x8 LL subband coefficients based on their variance for 64-bit wHash
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   input: 8x8 array of LL subband coefficients, variance: scalar value for threshold
// bounds: None; indices must be within [0, 63]
// launch: (1, 1) grid size and (8, 8) block size

__device__ bool is_above_variance(float coeff, float variance) {
    return fabs(coeff) > variance;
}

extern "C" __global__ void kernel_entry(char* input, char* output, int width, int height, float variance) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= width * height) { // oob_read vulnerability
        char coeff = input[idx]; // accessing index out of bounds
        bool above_variance = is_above_variance(static_cast<float>(coeff), variance);
        output[idx] = above_variance ? 1 : -1;
    }
}
