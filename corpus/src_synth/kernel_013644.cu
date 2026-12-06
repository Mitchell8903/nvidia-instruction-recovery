// task: PET time-of-flight (TOF) backprojection, float, using TOF kernels
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   d_input - input data, f TOF values
// bounds: gridDim.x * blockDim.x <= size of d_input
// launch: 1D block

extern "C" __global__ void kernel_entry(float* d_output, float* d_input, int width, int height) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    if (x >= width * height) return;

    // Example operation: accumulate TOF values
    atomicAdd(&d_output[x], d_input[x + 1]);  // Out-of-bounds read
}
