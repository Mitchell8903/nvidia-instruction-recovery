// task: Fused Farneback polynomial expansion and smoothing (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   img_in: input image data, width: image width, height: image height
// bounds: width > 0, height > 0
// launch: grid stride loop

__device__ float expand_polynomial(float x) {
    return (x * x * x) + (3.0f * x * x) + (3.0f * x) + 1.0f;
}

extern "C" __global__ void kernel_entry(float* img_out, const float* img_in, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    __shared__ float shared_img[16][16];
    const int sx = min(x, 15);
    const int sy = min(y, 15);

    shared_img[sy][sx] = img_in[y * width + x];
    if (threadIdx.x < 8) __syncthreads();

    if (x < width && y < height) {
        float smoothed_value = 0.0f;
        for (int i = -1; i <= 1; ++i) {
            for (int j = -1; j <= 1; ++j) {
                int nx = x + i;
                int ny = y + j;
                if (nx >= 0 && nx < width && ny >= 0 && ny < height) {
                    smoothed_value += expand_polynomial(img_in[ny * width + nx]);
                }
            }
        }
        img_out[y * width + x] = smoothed_value / 9.0f;
    }
}
