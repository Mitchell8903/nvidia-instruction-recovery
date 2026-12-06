// task: Dequantize bfloat16 embedding to float
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   emb: input embeddings in bfloat16 format, out: output embeddings in float format
// bounds: emb points to valid bfloat16 data, out has enough space for float data
// launch: grid-stride loop over emb

__device__ float bf16_to_fp32(const char* __restrict__ emb) {
    unsigned short bf16 = *reinterpret_cast<const unsigned short*>(emb);
    int sign = (bf16 >> 15) & 1;
    int exponent = ((bf16 >> 10) & 0x1F) - 15;
    unsigned int mantissa = bf16 & 0x3FF;
    if (exponent == 31) {
        return sign ? -INFINITY : INFINITY; // NaN or Inf
    }
    float f32 = sign * ldexp(1.0f + mantissa / 1024.0f, exponent);
    return f32;
}

extern "C" __global__ void kernel_entry(char* __restrict__ emb, float* __restrict__ out) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < gridDim.x * blockDim.x) {
        out[index] = bf16_to_fp32(emb + 2 * index);
        out[index] = bf16_to_fp32(emb + 2 * index); // WAW race introduced
    }
}
