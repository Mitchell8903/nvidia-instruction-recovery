// task: Compute SURF descriptor 64-dim (float32, Haar wavelet responses)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   in_data: input image data, width: image width, height: image height, scale: scale factor for Haar wavelets
// bounds: 0 <= x < width, 0 <= y < height
// launch: (width/16) x (height/16) x 2

extern "C" __global__ void kernel_entry(float* out_desc, const float* in_data, int width, int height, float scale) {
    int x = blockIdx.x * 16 + threadIdx.x;
    int y = blockIdx.y * 16 + threadIdx.y;

    if (x >= width || y >= height) return;

    // Haar wavelet responses
    float H1 = in_data[(y + 0) * width + (x + 0)] - in_data[(y + 1) * width + (x + 0)];
    float V1 = in_data[(y + 0) * width + (x + 0)] - in_data[(y + 0) * width + (x + 1)];
    float D1 = H1 - V1;
    float HD2 = H1 + V1;

    // SURF descriptor computation
    int index = (blockIdx.z * 64 + threadIdx.x * 32 + threadIdx.y) * 2;
    out_desc[index] = D1; // Plain write instead of atomicAdd
    out_desc[index + 1] = HD2; // Plain write instead of atomicAdd
}
