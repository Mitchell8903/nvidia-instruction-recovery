// task: Embed spread spectrum `float` watermark into DWT sub-bands using texture memory for DWT filters.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   watermark_data: pointer to watermark data (float)
//         watermark_size: size of watermark data (int)
//         dwt_subbands: pointer to DWT sub-bands (float)
//         dwt_subbands_size: size of DWT sub-bands (int)
// bounds: watermark_data_size <= 1024, dwt_subbands_size is multiple of 512
// launch: gridDim.x * blockDim.x >= dwt_subbands_size

extern "C" __global__ void kernel_entry(float* watermark_data, int watermark_size, float* dwt_subbands, int dwt_subbands_size) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= dwt_subbands_size) return;

    // Load sub-band data with bounds check
    float sub_band_value = 0.0f;
    if (idx < dwt_subbands_size) {
        sub_band_value = dwt_subbands[idx];
    }

    // Embed watermark into sub-band using a simple spread spectrum method
    float watermarked_value = sub_band_value + watermark_data[idx % watermark_size] * 1e-5f;

    // Store watermarked value back to DWT sub-bands with bounds check
    if (idx < dwt_subbands_size) {
        dwt_subbands[idx + 1] = watermarked_value;  // Out-of-bounds write
    }
}
