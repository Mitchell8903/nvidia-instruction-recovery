// task: Convert RGB to YUV `float` out-of-place
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   in: input RGB float data, out: output YUV float data, width: image width, height: image height
// bounds: in and out must be allocated with sufficient size for width * height elements each; width and height must be positive
// launch: gridDim.x and blockDim.x must both be 1
extern "C" __global__ void kernel_entry(float* in, float* out, int width, int height) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < static_cast<long long>(width * height)) {
        float r = in[idx * 3];
        float g = in[idx * 3 + 1];
        float b = in[idx * 3 + 2];

        out[idx * 3] = 0.299f * r + 0.587f * g + 0.114f * b;
        out[idx * 3 + 1] = -0.168736f * r - 0.331264f * g + 0.5f * b;
        out[idx * 3 + 2] = 0.5f * r - 0.418688f * g - 0.081312f * b;

        __syncthreads(); // Introduce barrier divergence
    }
}
