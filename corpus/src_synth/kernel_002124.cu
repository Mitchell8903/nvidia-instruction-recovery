// task: Calculate 2D float phase spectrum from complex float2 FFT output
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   comp_in: input complex 2D array of size (width * height)
// bounds: width and height must be multiples of block dimensions
// launch: gridDim.x = (width + blockDim.x - 1) / blockDim.x, gridDim.y = (height + blockDim.y - 1) / blockDim.y
extern "C" __global__ void kernel_entry(float2* comp_in, float* phase_out, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    // Modified to introduce out-of-bounds read
    if (x <= width || y >= height) { // Change '<=' to '<'
        return;
    }

    int idx = y * width + x;
    float2 complex_val = comp_in[idx]; // Out-of-bounds access here
    phase_out[idx] = atan2f(complex_val.y, complex_val.x);
}
