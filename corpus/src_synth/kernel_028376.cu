// task: Batched Delta coefficients for 20 half MFCCs, using `__ldg` for input
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const float* __restrict__ input, 
    const float* __restrict__ delta_coeffs,
    float* __restrict__ output,
    int num_samples,
    int mfcc_count) {

    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < num_samples * mfcc_count) {
        int sample_idx = idx / mfcc_count;
        int mfcc_idx = idx % mfcc_count;

        // Bounds check for input access
        if (sample_idx < num_samples && mfcc_idx < 20) {
            float value = __ldg(&input[idx]);
            float delta = 0.0f;

            // Calculate delta using precomputed coefficients
            if (mfcc_idx > 0) {
                delta += delta_coeffs[mfcc_idx * 2 - 2] * __ldg(&input[sample_idx * mfcc_count + mfcc_idx - 1]);
            }
            if (mfcc_idx < 19) {
                delta += delta_coeffs[mfcc_idx * 2 - 1] * __ldg(&input[sample_idx * mfcc_count + mfcc_idx + 1]);
            }

            output[idx] = value + delta;
        } else {
            output[idx] = 0.0f; // Handle out-of-bounds with zero
        }
    }
}
