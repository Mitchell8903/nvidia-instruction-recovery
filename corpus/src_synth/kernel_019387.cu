// task: Image patch rotation for ORB (uint8, bilinear interpolation)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   input_image: [input image data], output_image: [output image data], patch_size: [size of the patch to rotate]
// bounds: input_image is a 2D array, output_image is a 2D array with dimensions at least as large as input_image
// launch: grid stride loop over the pixels in the input image

extern "C" __global__ void kernel_entry(const unsigned char* input_image, unsigned char* output_image, int patch_size) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= patch_size || y >= patch_size) return;

    const float angle = 45.0f; // Example rotation angle
    const float cos_angle = cos(angle * M_PI / 180.0f);
    const float sin_angle = sin(angle * M_PI / 180.0f);

    float new_x = (x - patch_size / 2) * cos_angle - (y - patch_size / 2) * sin_angle + patch_size / 2;
    float new_y = (x - patch_size / 2) * sin_angle + (y - patch_size / 2) * cos_angle + patch_size / 2;

    if (new_x < 0 || new_x >= patch_size || new_y < 0 || new_y >= patch_size) return;

    int x1 = floor(new_x);
    int y1 = floor(new_y);
    float u = new_x - x1;
    float v = new_y - y1;

    const unsigned char* row1 = input_image + (y1 * patch_size + x1);
    const unsigned char* row2 = input_image + ((y1 + 1) * patch_size + x1);

    // WAW data race vulnerability introduced here
    output_image[(y * patch_size + x)] = static_cast<unsigned char>(
        u * (v * (row1[1] - row1[0]) + (1.0f - v) * (row2[1] - row2[0])) +
        (1.0f - u) * (v * (row1[patch_size] - row1[patch_size - 1]) + (1.0f - v) * (row2[patch_size] - row2[patch_size - 1]))
    );
}
