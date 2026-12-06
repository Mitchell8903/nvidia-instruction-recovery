// task: Quantize 8x8 DCT coefficients (int16 input, scalar quantizer)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   in: int16[64] - input DCT coefficients
// bounds: in[i] is within [-32768, 32767]
// launch: grid size = (1, 1), block size = (8, 8)

__device__ int quantize(int16_t value, float quantizer) {
    if (value >= 0) {
        return __float2int_rn(value / quantizer);
    } else {
        return __float2int_rn(value / quantizer);
    }
}

extern "C" __global__ void kernel_entry(int16_t* in, int16_t* out, float quantizer) {
    const int idx = threadIdx.y * 8 + threadIdx.x;
    if (idx < 64) {
        out[idx] = quantize(in[idx], quantizer); // Injected WAW data race here
    }
}
