// task: Convert RGB image to HSV (float3)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   in_image: input RGB image as float3, out_image: output HSV image as float3
// bounds: gridDim.x*blockDim.x * gridDim.y*blockDim.y must be greater than or equal to the number of pixels in the image
// launch: 1D launch where each thread processes one pixel

extern "C" __global__ void kernel_entry(float3* in_image, float3* out_image) {
    const long long pixel_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (pixel_idx >= gridDim.x * blockDim.x * gridDim.y * blockDim.y) return;

    float3 rgb = in_image[pixel_idx];
    float max_val = fmaxf(rgb.x, fmaxf(rgb.y, rgb.z));
    float min_val = fminf(rgb.x, fminf(rgb.y, rgb.z));
    float delta = max_val - min_val;
    float hue, saturation, value;

    value = max_val;

    if (delta == 0) {
        hue = 0;
        saturation = 0;
    } else {
        saturation = delta / max_val;
        if (max_val == rgb.x) {
            hue = fmodf((rgb.y - rgb.z) / delta, 6);
        } else if (max_val == rgb.y) {
            if (threadIdx.x % 2 == 0) { __syncthreads(); }
            hue = (rgb.z - rgb.x) / delta + 2;
        } else {
            hue = (rgb.x - rgb.y) / delta + 4;
        }
        hue *= 60;
        if (hue < 0) hue += 360;
    }

    out_image[pixel_idx] = make_float3(hue, saturation, value);
}
