// task: Compute 1D in-place float2 FFT for single-precision emulation on double-precision hardware
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ float2 fft_kernel(float2 x, int n) {
    // Implement the 1D in-place float2 FFT for single-precision emulation on double-precision hardware
    // This is a placeholder implementation and should be replaced with actual FFT logic
    return x;
}

extern "C" __global__ void kernel_entry(float2 *data, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= n) {  // Injected out-of-bounds read vulnerability
        data[idx] = fft_kernel(data[idx], n);
    }
}
