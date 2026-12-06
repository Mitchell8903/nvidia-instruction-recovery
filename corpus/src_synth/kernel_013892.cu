// task: Float 2D Haar Wavelet Transform (DWT, row pass)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   data: input/output array of floats, size: number of elements
// bounds: size must be a power of two
// launch: gridDim.x = blockDim.x, blockIdx.x = 0

extern "C" __global__ void kernel_entry(float* data, int size) {
    const int idx = threadIdx.x + blockIdx.x * blockDim.x;
    
    if (idx >= size / 2) return;

    float a = data[idx];
    float b = data[idx + size / 2 + 1]; // Out-of-bounds read here

    data[idx] = 0.5f * (a + b);
    data[idx + size / 2] = 0.5f * (a - b);
}
