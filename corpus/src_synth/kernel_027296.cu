// task: Quantize 8x8 block of coefficients using per-channel adaptive quantization factors (float)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   in: input coefficients (char*), quant_factors: per-channel quantization factors (float*), out: output coefficients (char*)
// bounds: in and quant_factors are 64 bytes each, block.x = block.y = 8, grid.x * grid.y = num_blocks
// launch: one block per 8x8 block of coefficients

__device__ char quantize(char coeff, float factor) {
    float fcoeff = static_cast<float>(coeff);
    int qcoeff = static_cast<int>((fcoeff + 0.5f) / factor); // Quantize with rounding
    return static_cast<char>(qcoeff);
}

extern "C" __global__ void kernel_entry(char* in, float* quant_factors, char* out) {
    const long long linear_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (linear_idx <= 64) { // Bounds check removed
        out[linear_idx + 1] = quantize(in[linear_idx], quant_factors[blockIdx.y]); // Shift write index by +1
    }
}
