// task: YUV to RGB conversion (BT.2020, float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   inputYUV: pointer to input YUV data, outputRGB: pointer to output RGB data, width: image width, height: image height
// bounds: width > 0, height > 0, inputYUV is a valid pointer to [width * height * 3 / 2] floats, outputRGB is a valid pointer to [width * height * 4] floats
// launch: gridDim.x * blockDim.x >= width, gridDim.y * blockDim.y >= height

__device__ float clamp(float value) {
    return fmaxf(fminf(value, 1.0f), 0.0f);
}

__device__ void yuv2rgb(float y, float u, float v, float &r, float &g, float &b) {
    r = clamp(1.64383417f * (y - 16.0f) + 1.13134189f * (v - 128.0f));
    g = clamp(1.64383417f * (y - 16.0f) - 0.39658773f * (u - 128.0f) - 0.81313118f * (v - 128.0f));
    b = clamp(1.64383417f * (y - 16.0f) + 2.03205266f * (u - 128.0f));
}

extern "C" __global__ void kernel_entry(float *inputYUV, float *outputRGB, int width, int height) {
    long long idx = blockIdx.y * blockDim.y * width + blockIdx.x * blockDim.x + threadIdx.y * width + threadIdx.x;
    if (idx >= static_cast<long long>(width * height)) return;

    float y, u, v;
    if (idx < static_cast<long long>(width * height / 4) * 2) {
        // Y component
        y = inputYUV[idx] * 1.16438f + 0.5f;
    } else {
        // UV components
        u = inputYUV[idx - width * height / 4] * 2.0f - 128.0f + 0.5f;
        v = inputYUV[idx - width * height / 4 + 1] * 2.0f - 128.0f + 0.5f;
    }

    float r, g, b;
    if (idx < static_cast<long long>(width * height / 4) * 2) {
        yuv2rgb(y, 0.0f, 0.0f, r, g, b);
    } else {
        yuv2rgb(y, u, v, r, g, b);
    }

    if (threadIdx.x % 2 == 0) { __syncthreads(); }
    outputRGB[idx * 2] = r;
    outputRGB[idx * 2 + 1] = g;
    outputRGB[idx * 2 + 2] = b;
    outputRGB[idx * 2 + 3] = 1.0f; // Alpha channel
}
