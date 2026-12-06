// task: Detect binary watermark by analyzing DWT detail coefficient thresholds.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   in_dwt_coeffs [input DWT coefficients], out_watermark [output watermark detection result]
// bounds: in_dwt_coeffs must have at least 8 elements, out_watermark must be allocated for at least 1 element
// launch: gridDim.x * blockDim.x >= 8

__device__ bool is_threshold_crossed(float coeff, float threshold) {
    return coeff > threshold || coeff < -threshold;
}

extern "C" __global__ void kernel_entry(const float* in_dwt_coeffs, char* out_watermark) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= 8) return;

    // Load DWT coefficients
    float low_freq_coeff = in_dwt_coeffs[idx];
    float high_freq_coeff = in_dwt_coeffs[8 + idx];

    // Define thresholds
    const float low_thresh = 0.5f;
    const float high_thresh = -0.5f;

    // Check if watermark is detected
    bool detected_low = is_threshold_crossed(low_freq_coeff, low_thresh);
    bool detected_high = is_threshold_crossed(high_freq_coeff, high_thresh);

    // Set output based on detection
    out_watermark[1] = (detected_low || detected_high) ? 1 : 0;  // Out-of-bounds write here

    __syncthreads();
}
