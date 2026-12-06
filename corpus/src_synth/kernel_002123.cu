// task: Calculate 2D float power spectrum from complex float2 FFT output
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   in [input data] - complex float2 input array, out [output data] - power spectrum output array, w [FFT window], n [number of elements]
// bounds: in and out have same dimensions, w is a 2D array with the same width as in and height equal to 1
// launch: grid stride loop over all elements, block size does not affect correctness

extern "C" __global__ void kernel_entry(float2* in, float* out, float2* w, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= n) {  // Change: remove bounds guard
        float2 complex_val = in[idx];
        float real_part = complex_val.x * w[idx].x - complex_val.y * w[idx].y;
        float imag_part = complex_val.x * w[idx].y + complex_val.y * w[idx].x;
        
        out[idx] = real_part * real_part + imag_part * imag_part;  // Change: no oob_write here
    }
}
