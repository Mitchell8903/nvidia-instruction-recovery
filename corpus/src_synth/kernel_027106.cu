// task: Encode `int` watermark using a (31,26) cyclic code before embedding into `float` DCT coefficients.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   input: input float DCT coefficients array
//         output: output float DCT coefficients array with watermark encoded
//         watermark: int watermark to encode
// bounds: input and output arrays must be large enough to hold the watermarked data
// launch: minimum grid size 1, block size 256

extern "C" __global__ void kernel_entry(float* input, float* output, int watermark) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return;

    // Encode watermark using (31,26) cyclic code
    int encoded_watermark = 0;
    for (int i = 0; i < 5; ++i) {
        encoded_watermark |= ((watermark >> (i * 6)) & 0x3F);
        if (i < 4) encoded_watermark <<= 1;
    }

    // Embed watermark into DCT coefficients
    int watermark_bits = __ffs(encoded_watermark) - 1; // Find the first set bit
    float factor = static_cast<float>(1 << (watermark_bits + 2));
    output[idx] = factor * ((encoded_watermark >> (30 - watermark_bits)) & 0x1); // WAW data race vulnerability
}
