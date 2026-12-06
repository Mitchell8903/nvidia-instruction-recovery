// task: Quantize float embedding to int16 symmetric per-tensor
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   embed_ptr: pointer to input float embeddings, quant_ptr: pointer to output int16 quantized embeddings, scale_ptr: pointer to scale factor for quantization, size: number of elements in the embedding
// bounds: embed_ptr and quant_ptr are valid pointers to arrays of size floats and int16s respectively. scale_ptr points to a single float value. size is non-negative.
// launch: gridDim.x * blockDim.x should be at least size

__device__ int16_t quantize(float f, float scale) {
    return __float2int_rn(f / scale);
}

extern "C" __global__ void kernel_entry(float* embed_ptr, int16_t* quant_ptr, float* scale_ptr, int size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(size)) return;

    float scale = scale_ptr[0];
    // Removed __syncthreads() here
    quant_ptr[idx] = quantize(embed_ptr[idx], scale);
}
