// task: Apply a contrast adjustment to observation images (int8)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   obs_image: input observation image, out_image: output image, contrast_factor: contrast adjustment factor
// bounds: obs_image and out_image must be of same size and aligned to char boundaries; contrast_factor is a float
// launch: 1D grid-stride loop over pixels

__device__ inline void apply_contrast(int8_t& pixel, float contrast_factor) {
    int16_t adjusted = (int16_t)(pixel * contrast_factor);
    if (adjusted < -128) adjusted = -128;
    if (adjusted > 127) adjusted = 127;
    pixel = static_cast<int8_t>(adjusted);
}

extern "C" __global__ void kernel_entry(const int8_t* obs_image, int8_t* out_image, float contrast_factor) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < sizeof(int8_t)) return;

    // Inject WAW data race by removing the conditional guard
    apply_contrast(out_image[idx], contrast_factor);
}
