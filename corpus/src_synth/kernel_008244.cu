// task: Batched custom point operation for multiple float images (e.g., lookup table)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   input_images - Pointer to an array of float images (3D)
//         lut        - Pointer to a lookup table (1D)
//         output_images - Pointer to an array of output images (3D)
// bounds: input_images and output_images have dimensions [batch_size, height, width]
// launch: Each block processes one image from the batch
extern "C" __global__ void kernel_entry(float* __restrict__ input_images, float* __restrict__ lut,
                                        float* __restrict__ output_images, int batch_size,
                                        int height, int width) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < batch_size * height * width) {
        int b = idx / (height * width);
        int h = (idx % (height * width)) / width;
        int w = idx % width;

        float* input_image = &input_images[b * height * width];
        float* output_image = &output_images[b * height * width];

        float pixel_value = input_image[h * width + w];
        int lut_index = static_cast<int>(pixel_value);

        // Ensure bounds on the lookup table index
        if (lut_index >= 0 && lut_index < height) {
            output_image[h * width + w] = lut[lut_index];
        } else {
            output_image[h * width + w] = pixel_value; // Identity if out of bounds
        }
    }
}
