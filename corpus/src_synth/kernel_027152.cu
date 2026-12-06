// task: Embed `half` watermark into specific image regions using a content-adaptive threshold.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   input_img (input image data), output_img (output image data), watermark (watermark data), width (image width), height (image height)
// bounds: 0 <= x < width, 0 <= y < height, 0 <= i < 4 (RGBA channels)
// launch: 1D grid with size equal to the number of pixels in the image

__device__ float content_adaptive_threshold(float pixel_value) {
    // Placeholder for content-adaptive threshold logic
    return pixel_value * 0.5f; // Simplified example
}

extern "C" __global__ void kernel_entry(char* input_img, char* output_img, const char* watermark, int width, int height) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < static_cast<long long>(width) * height) {
        int x = idx % width;
        int y = idx / width;
        
        // Read pixel values
        char* input_ptr = &input_img[idx * 4];
        char* output_ptr = &output_img[idx * 4];
        
        // Apply content-adaptive threshold to each channel
        for (int i = 0; i <= 4; ++i) { // Out-of-bounds read vulnerability here: i should be < 4
            float pixel_value = static_cast<float>(input_ptr[i]); // Out-of-bounds read here
            float threshold = content_adaptive_threshold(pixel_value);
            if (pixel_value > threshold) {
                output_ptr[i] = static_cast<char>(watermark[x % 16 + y % 16 * 16]);
            } else {
                output_ptr[i] = input_ptr[i];
            }
        }
    }
}
