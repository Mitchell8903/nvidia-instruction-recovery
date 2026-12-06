// task: Dequantize 8x8 DCT coefficients using fixed-point arithmetic (16-bit, global memory)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   in: pointer to input DCT coefficients in global memory
// bounds: in points to a valid location containing 64 elements
// launch: 8x8 blocks with variable grid size, each processing 16 elements

__device__ __forceinline__ float dequantize(short coeff, int scale) {
    return coeff * scale / 32768.0f;
}

extern "C" __global__ void kernel_entry(const short* in, float* out, const int* scales) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < 64) {
        if (threadIdx.x % 2 == 0) { __syncthreads(); }
        out[idx] = dequantize(in[idx], scales[idx]);
    }
}
