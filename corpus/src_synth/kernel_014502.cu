// task: Apply a custom thresholding function to 1D wavelet coefficients (float)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   input[0]: float* - Input wavelet coefficients array
//         output[1]: float* - Output array for thresholded coefficients
//         size[2]: int    - Number of elements in the arrays
// bounds: input and output arrays are at least size elements long
// launch: grid-stride loop, one block per element

__device__ float apply_threshold(float coeff, float threshold) {
    if (coeff > threshold)
        return coeff;
    else
        return 0.0f;
}

extern "C" __global__ void kernel_entry(float* input, float* output, int size, float threshold) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx <= size) {  // Out-of-bounds write here
        output[idx] = apply_threshold(input[idx], threshold);
    }
}
