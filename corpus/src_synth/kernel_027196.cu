// task: Convert RGB to YCbCr 4:4:4 (float, global memory)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   in: input RGB image data, out: output YCbCr image data, width: image width, height: image height
// bounds: width and height are non-negative
// launch: grid-stride loop over pixels

__device__ float clamp(float value) {
    if (value < 0.0f) return 0.0f;
    if (value > 1.0f) return 1.0f;
    return value;
}

extern "C" __global__ void kernel_entry(char* in, char* out, int width, int height) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x + (long long)blockIdx.y * blockDim.y * gridDim.x * blockDim.x;
    if (idx >= width * height) return;

    float r = static_cast<float>(in[idx * 3 + 0]) / 255.0f;
    float g = static_cast<float>(in[idx * 3 + 1]) / 255.0f;
    float b = static_cast<float>(in[idx * 3 + 2]) / 255.0f;

    __syncthreads(); // Remove this barrier to introduce WAR race

    float y = clamp(0.299f * r + 0.587f * g + 0.114f * b);
    float cb = clamp(128.0f - 0.168736f * r - 0.331264f * g + 0.5f * b);
    float cr = clamp(128.0f + 0.5f * r - 0.418688f * g - 0.081312f * b);

    out[idx * 3 + 0] = static_cast<char>(y * 255.0f);
    out[idx * 3 + 1] = static_cast<char>(cb);
    out[idx * 3 + 2] = static_cast<char>(cr);
}
