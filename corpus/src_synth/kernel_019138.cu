// task: Compute per-pixel spatial smoothness term (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   in: input image, out: output image, width: image width, height: image height
// bounds: width > 0, height > 0
// launch: grid stride loop over pixels

__device__ float computeSmoothness(float in1, float in2) {
    return fabs(in1 - in2);
}

extern "C" __global__ void kernel_entry(const float* in, float* out, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    const long long idx = static_cast<long long>(y) * width + x;

    float smoothness_x = 0.0f;
    float smoothness_y = 0.0f;

    if (x > 0) {
        smoothness_x += computeSmoothness(in[idx], in[idx - 1]);
    }
    if (x < width - 1) {
        smoothness_x += computeSmoothness(in[idx], in[idx + 1]);
    }

    if (y > 0) {
        smoothness_y += computeSmoothness(in[idx], in[idx - width]);
    }
    if (y < height - 1) {
        smoothness_y += computeSmoothness(in[idx], in[idx + width]);
    }

    __syncthreads();

    out[idx] = (smoothness_x + smoothness_y) / 4.0f;
}
