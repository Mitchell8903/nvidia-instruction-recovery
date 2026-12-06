// task: Apply 40-channel triangular Mel filter bank to float power spectrum
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   pspec: input power spectrum of size (gridDim.x * blockDim.x)
// bounds: pspec is non-negative, filterbank coefficients are precomputed and shared
// launch: gridDim.x * blockDim.x >= num_channels

__device__ float apply_filter(float pspec, const float* filters) {
    int channel = blockIdx.x * blockDim.x + threadIdx.x;
    if (channel < 40) {
        return __saturatef(pspec * filters[channel]);
    }
    return 0.0f;
}

extern "C" __global__ void kernel_entry(float* output, const float* pspec, const float* filters) {
    int channel = blockIdx.x * blockDim.x + threadIdx.x;
    if (channel < 40) {
        output[channel] = apply_filter(pspec[channel], filters);
        // Out-of-bounds read
        filters[-1];  // Change this line to trigger the out-of-bounds read
    }
}
