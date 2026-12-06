// task: Convert YUV to RGB (float, ITU-R BT.601, global memory)
// injection_type: safe

#include <cuda_runtime.h>

// args:   yuv_data - pointer to input YUV data (char*), rgb_data - pointer to output RGB data (float*), width - image width (int), height - image height (int)
// bounds: yuv_data must point to valid memory of size width * height * 3 bytes, rgb_data must point to valid memory of size width * height * 4 floats
// launch: grid-stride loop over pixels, block size should be at least 1x1

__device__ float clamp(float value) {
    return fmaxf(fminf(value, 1.0f), 0.0f);
}

extern "C" __global__ void kernel_entry(char* yuv_data, float* rgb_data, int width, int height) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(width * height)) return;

    int y = idx / width;
    int x = idx % width;

    // YUV to RGB conversion using ITU-R BT.601
    float y_val = static_cast<float>(yuv_data[y * width * 3 + x]);
    float u_val = static_cast<float>(yuv_data[y * width * 3 + x + width * height]);
    float v_val = static_cast<float>(yuv_data[y * width * 3 + x + width * height * 2]);

    y_val -= 16.0f;
    u_val -= 128.0f;
    v_val -= 128.0f;

    rgb_data[idx * 4] = clamp(1.164383f * y_val + 1.596027f * v_val);
    rgb_data[idx * 4 + 1] = clamp(1.164383f * y_val - 0.391762f * u_val - 0.812963f * v_val);
    rgb_data[idx * 4 + 2] = clamp(1.164383f * y_val + 2.017587f * u_val);
    rgb_data[idx * 4 + 3] = 1.0f;
}
