// task: Correct a fish-eye lens distortion in an image (RGBA float4)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   rgba_in: input RGBA image, rgba_out: output RGBA image, width: image width, height: image height
// bounds: width and height must be positive integers
// launch: grid-stride loop over all pixels

extern "C" __global__ void kernel_entry(float4* rgba_in, float4* rgba_out, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    const int idx = y * width + x;

    // Simple fish-eye distortion formula: radius^2 = ((x - center_x)^2 + (y - center_y)^2)
    const float center_x = width / 2.0f;
    const float center_y = height / 2.0f;
    const float dx = x - center_x;
    const float dy = y - center_y;
    const float radius_squared = dx * dx + dy * dy;

    // Distortion coefficient
    const float k = 0.5f; // Adjust as needed

    if (radius_squared > 1e-6) {
        const float r = sqrt(radius_squared);
        const float new_r = radius_squared / (1 + k * radius_squared);

        const float new_dx = new_r * dx / r;
        const float new_dy = new_r * dy / r;

        const int new_x = center_x + new_dx + 1; // Shift by +1
        const int new_y = center_y + new_dy;

        if (new_x >= 0 && new_x < width && new_y >= 0 && new_y < height) {
            rgba_out[idx] = rgba_in[new_y * width + new_x];
        } else {
            rgba_out[idx] = make_float4(0.0f, 0.0f, 0.0f, 1.0f); // Black pixel for out-of-bounds
        }
    } else {
        rgba_out[idx] = rgba_in[idx]; // No distortion for center pixel
    }
}
