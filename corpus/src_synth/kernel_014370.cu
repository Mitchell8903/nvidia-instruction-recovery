// task: Scale 1D wavelet coefficients by a constant factor (float)
// injection_type: oob_read

// args:   input: pointer to the input wavelet coefficients, scale: constant factor to multiply by
// bounds: input points are indexed from 0 to N-1
// launch: grid-stride loop over all points

#include <cuda_runtime.h>

__device__ float apply_scale(float coeff, float scale) {
    return coeff * scale;
}

extern "C" __global__ void kernel_entry(float* output, const float* input, float scale, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    // Bounds check removed
    // if (idx < 0 || idx >= N) return;

    output[idx] = apply_scale(input[idx], scale);
}
