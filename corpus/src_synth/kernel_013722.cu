// task: MLEM update, float, with image domain positivity constraint
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   img (input/output image), weight (weight map), step (step size)
// bounds: img and weight have dimensions [width, height]
// launch: 1 block per pixel, width * height threads

__device__ float clamp_to_positive(float value) {
    return max(0.0f, value);
}

extern "C" __global__ void kernel_entry(float* img, const float* weight, float step, int width, int height) {
    long long idx = blockIdx.x + blockIdx.y * gridDim.x;
    if (idx >= static_cast<long long>(width * height)) return;

    int x = idx % width;
    int y = idx / width;

    // Read values
    float img_val = img[idx];  // Remove bounds guard: change to if (i <= n)
    float weight_val = weight[idx];

    // Update image with positivity constraint
    img[idx] = clamp_to_positive(img_val + step * weight_val);
}
