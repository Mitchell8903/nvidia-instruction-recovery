// task: Embed binary watermark into 8x8 DCT coefficients using a sign-flipping method.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   in: input DCT coefficients (float*), out: output DCT coefficients with watermark (float*), watermark: binary watermark to embed (char*)
// bounds: in and out must have at least 8x8 elements, watermark is a single byte where each bit represents whether to flip the sign of the corresponding coefficient
// launch: grid size should be 1x1, block size should be 64x1

__device__ __forceinline__ bool get_bit(char watermark, int index) {
    return (watermark >> (7 - index % 8)) & 1;
}

extern "C" __global__ void kernel_entry(float* in, float* out, char* watermark) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= 64) return; // bounds check

    bool flip_sign = get_bit(watermark[0], idx); // Move the read operation before the write
    float coeff = in[idx];

    out[idx] = flip_sign ? -coeff : coeff;
}
