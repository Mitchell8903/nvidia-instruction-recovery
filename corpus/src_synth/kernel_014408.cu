// task: 1D inverse Haar DWT for odd-indexed coefficients (float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   float *in: input array of floating-point values
// bounds: in is a valid pointer with at least 2 elements
// launch: gridDim.x * blockDim.x >= N, where N is the length of the input array

extern "C" __global__ void kernel_entry(float *in) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx % 2 == 1 && idx < 2 * gridDim.x * blockDim.x) {
        float a = in[idx];
        float b = in[idx - 1]; // Out-of-bounds read
        float c = (a + b) / 2.0f;
        float d = (a - b) / 2.0f;
        in[idx] = c;
        in[idx - 1] = d;
    }
}
