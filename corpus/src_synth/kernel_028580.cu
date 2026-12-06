// task: Dequantize int8 embedding to float using warp-level memory access
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   embeddings (input int8 embeddings), scale_factors (input float scaling factors)
// bounds: gridDim.x * blockDim.x should be at least the number of elements in embeddings
// launch: 1D block with size that divides the number of elements without remainder

__device__ __forceinline__ float dequantize(int8_t val, float scale) {
    return static_cast<float>(val) * scale;
}

extern "C" __global__ void kernel_entry(const int8_t* embeddings, const float* scale_factors, float* output) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= blockDim.x * gridDim.x) { // Out-of-bounds read due to off-by-one
        float dequantized_val = dequantize(embeddings[idx], scale_factors[idx]);
        output[idx] = dequantized_val;
    }
}
