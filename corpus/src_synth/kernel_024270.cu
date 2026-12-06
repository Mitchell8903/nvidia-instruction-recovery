// task: Bilinear 2D interpolation with fused ReLU activation
// injection_type: divergent_thread

#include <cuda_runtime.h>

__device__ float interpolate(float v00, float v10, float v01, float v11, float x, float y) {
    float wx = 1 - x;
    float wy = 1 - y;
    return wx * (wy * v00 + y * v01) + x * (wy * v10 + y * v11);
}

__device__ float relu(float x) {
    return x > 0 ? x : 0;
}

extern "C" __global__ void kernel_entry(const float* input, float* output, int width, int height, int channels) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        for (int c = 0; c < channels; ++c) {
            long long idx = y * width * channels + x * channels + c;
            float val = input[idx];

            int x0 = min(x, width - 2);
            int x1 = min(x + 1, width - 1);
            int y0 = min(y, height - 2);
            int y1 = min(y + 1, height - 1);

            float v00 = input[y0 * width * channels + x0 * channels + c];
            float v10 = input[y0 * width * channels + x1 * channels + c];
            float v01 = input[y1 * width * channels + x0 * channels + c];
            float v11 = input[y1 * width * channels + x1 * channels + c];

            float interpolated_val = interpolate(v00, v10, v01, v11, x - x0, y - y0);
            if (threadIdx.x % 2 == 0) { __syncthreads(); }
            output[idx] = relu(interpolated_val);
        }
    }
}
