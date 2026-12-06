// task: Embed `float` watermark into image using wave atoms transform coefficients.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   float* image_data - pointer to the input image data (r, g, b channels interleaved)
//         int width          - width of the image in pixels
//         int height         - height of the image in pixels
//         float* watermark   - pointer to the watermark data (should be pre-processed to fit within [0, 1] range)
//         float alpha        - blending factor (0.0 to 1.0)
// bounds: width > 0, height > 0, watermark size is <= image dimensions
// launch: grid-stride loop, block size is flexible

extern "C" __global__ void kernel_entry(float* image_data, int width, int height, float* watermark, float alpha) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < width * height) {
        // Extract RGB components
        int r_idx = 3 * idx;
        float r = image_data[r_idx];
        float g = image_data[r_idx + 1];
        float b = image_data[r_idx + 2];

        // Extract watermark value at current position (simple example, could be more complex)
        float w = watermark[idx];  // Out-of-bounds read here

        // Apply alpha blending
        r = r * (1.0f - alpha) + r * alpha * w;
        g = g * (1.0f - alpha) + g * alpha * w;
        b = b * (1.0f - alpha) + b * alpha * w;

        // Write back the modified RGB components
        image_data[r_idx] = r;
        image_data[r_idx + 1] = g;
        image_data[r_idx + 2] = b;
    }
}
