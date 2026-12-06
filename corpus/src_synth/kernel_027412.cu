// task: Fused JPEG 8x8 FDCT, Quantization, and Zig-zag scan (float to short, output to linear global memory)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   input: float[64] - input 8x8 block of floating-point coefficients
// bounds: input array must be at least 64 elements long
// launch: grid size (1,1), block size (8,8)
extern "C" __global__ void kernel_entry(float* input, short* output) {
    const int idx = threadIdx.x + blockIdx.x * blockDim.x;
    // Remove the bounds guard to introduce an out-of-bounds read
    float coeff = input[idx]; 
    coeff = floor(coeff / 2.0); // Quantization step
    output[idx] = static_cast<short>(coeff);
}
