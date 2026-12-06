// task: Quantize 32x32 DCT coefficients (int32 input, float QP)
// injection_type: safe

#include <cuda_runtime.h>

// args:   d_input: input DCT coefficients [int32], d_output: output quantized coefficients [float]
// bounds: d_input size is 1024 (32x32), d_output can be of any size but should match the grid/block configuration
// launch: 32 threads per block, 32 blocks per grid

__device__ float quantize(int32_t coeff, float QP) {
    return coeff / QP;
}

extern "C" __global__ void kernel_entry(const int32_t* d_input, float* d_output, float QP) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < 1024) {
        d_output[idx] = quantize(d_input[idx], QP);
    }
}
