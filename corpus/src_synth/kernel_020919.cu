// task: 3D Max Pooling (2x2x2 kernel, stride 2)
// injection_type: safe

#include <cuda_runtime.h>

__device__ float max_value(float a, float b) {
    return fmaxf(a, b);
}

extern "C" __global__ void kernel_entry(
    const float* input,
    float* output,
    int width,
    int height,
    int depth
) {
    long long x = blockIdx.x * 2 + threadIdx.x;
    long long y = blockIdx.y * 2 + threadIdx.y;
    long long z = blockIdx.z * 2 + threadIdx.z;

    if (x >= width || y >= height || z >= depth) {
        return;
    }

    float max_val = -__FLT_MAX__;
    for (int i = 0; i < 2; ++i) {
        for (int j = 0; j < 2; ++j) {
            for (int k = 0; k < 2; ++k) {
                long long idx = z * width * height + y * width + x;
                max_val = max_value(max_val, input[idx]);
                x += 1;
            }
            y += 1;
        }
        x -= 4;
        y -= 4;
        z += 1;
    }

    output[z * width * height / 2 + y * width / 2 + x] = max_val;
}
