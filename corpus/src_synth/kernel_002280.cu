// task: Calculate transfer function for two 1D float2 FFT outputs
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   in1: Input FFT output 1, in2: Input FFT output 2, out: Output array to store transfer function
// bounds: None
// launch: Grid stride loop, each thread processes a single element

extern "C" __global__ void kernel_entry(float2* in1, float2* in2, float2* out) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= 1024) { // Introduce out-of-bounds read by extending the loop upper-bound
        out[idx] = make_float2(in1[idx].x / in2[idx].x, in1[idx].y / in2[idx].y);
    }
}
