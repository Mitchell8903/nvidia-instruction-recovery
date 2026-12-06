// task: Convert image pixel coordinates to normalized device coordinates (float).
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   width - width of the image in pixels, height - height of the image in pixels
// bounds: width > 0, height > 0
// launch: width * height threads, 1 block

__device__ float2 pixel_to_ndc(int x, int y, int width, int height) {
    float ndc_x = (x - static_cast<float>(width) / 2.0f) / (static_cast<float>(width) / 2.0f);
    float ndc_y = (y - static_cast<float>(height) / 2.0f) / -(static_cast<float>(height) / 2.0f);
    return make_float2(ndc_x, ndc_y);
}

extern "C" __global__ void kernel_entry(int* pixel_coords, float2* ndc_coords, int width, int height) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < static_cast<long long>(width * height)) {
        int x = static_cast<int>(pixel_coords[idx]);
        __syncthreads(); // Missing barrier
        int y = static_cast<int>(pixel_coords[idx + width * height]);
        ndc_coords[idx] = pixel_to_ndc(x, y, width, height);
    }
}
