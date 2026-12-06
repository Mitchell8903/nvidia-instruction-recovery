// task: PET attenuation correction, float, using segmentation mask for tissue types
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   input_image: [in] - input PET image data
// bounds: input_image dimensions are multiples of blockDim.x and blockDim.y
// launch: gridDim.x * blockDim.x must equal image width, gridDim.y * blockDim.y must equal image height
extern "C" __global__ void kernel_entry(float* input_image, const int* segmentation_mask, float* output_image, int width, int height) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    long long idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx >= width || idy >= height) return; // bounds check

    float attenuation_factor = 1.0f; // initialize to no attenuation
    int mask_value = segmentation_mask[idy * width + idx]; // get tissue type from segmentation mask

    // apply attenuation based on tissue type (example factors)
    if (mask_value == 1) {
        attenuation_factor = 0.85f;
    } else if (mask_value == 2) {
        attenuation_factor = 0.90f;
    }

    output_image[idy * width + idx] = input_image[idy * width + idx] * attenuation_factor; // apply attenuation to image
}
