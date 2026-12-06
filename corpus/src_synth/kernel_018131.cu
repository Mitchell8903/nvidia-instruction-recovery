// task: Extract local feature patches (float32, arbitrary rotation, texture sampling)
// injection_type: safe

#include <cuda_runtime.h>

// args:   input_image: input image data as 4-channel float32
//         output_patches: output patch data as 4-channel float32
//         patch_size: size of each patch (width and height)
//         image_width: width of the input image
//         image_height: height of the input image
// bounds: 0 <= x, y < image_width, image_height; 0 <= u, v < patch_size
// launch: gridDim.x * blockDim.x >= image_width; gridDim.y * blockDim.y >= image_height

extern "C" __global__ void kernel_entry(
    const float* input_image,
    float* output_patches,
    int patch_size,
    int image_width,
    int image_height) {
    
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= image_width || y >= image_height) {
        return;
    }

    for (int u = 0; u < patch_size; ++u) {
        for (int v = 0; v < patch_size; ++v) {
            const int input_index = (y + v) * image_width * 4 + (x + u) * 4;
            const int output_index = ((y * patch_size + v) * patch_size + u) * 4;

            for (int c = 0; c < 4; ++c) {
                output_patches[output_index + c] = input_image[input_index + c];
            }
        }
    }
}
