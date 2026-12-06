// task: Apply gamma correction to point intensities (float, in-place)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   input: pointer to input intensity data (float), n: number of points, gamma: gamma correction factor (float)
// bounds: input must not be NULL, n must be greater than 0
// launch: at least one block with one thread

__device__ float gamma_correction(float intensity, float gamma) {
    return powf(intensity, gamma);
}

extern "C" __global__ void kernel_entry(float* input, int n, float gamma) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx <= static_cast<long long>(n)) { // Out-of-bounds read introduced here
        input[idx] = gamma_correction(input[idx], gamma);
    }
}
