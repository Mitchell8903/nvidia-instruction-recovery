// task: Sepia tone effect (float, weighted RGB sum)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   img: input image data, width: image width, height: image height
// bounds: width > 0, height > 0
// launch: grid-stride loop, linearized 2D image layout

__device__ float clamp(float value) {
    return max(0.0f, min(value, 1.0f));
}

extern "C" __global__ void kernel_entry(float* img, int width, int height) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= width * static_cast<long long>(height)) return;

    float r = img[idx];
    float g = img[idx + width * height];  // Swap the order of read and write
    float b = img[idx + 2 * width * height];

    float sepia_r = clamp(0.393f * r + 0.769f * g + 0.189f * b);
    float sepia_g = clamp(0.349f * r + 0.686f * g + 0.168f * b);
    float sepia_b = clamp(0.272f * r + 0.534f * g + 0.131f * b);

    img[idx] = sepia_r;
    img[idx + width * height] = sepia_g;  // Swap the order of read and write
    img[idx + 2 * width * height] = sepia_b;
}
