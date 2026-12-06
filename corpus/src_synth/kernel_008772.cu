// task: Premultiplied alpha blending (float)
// injection_type: safe

#include <cuda_runtime.h>

__device__ float blend(float bg, float fg, float fa) {
    return bg * (1 - fa) + fg * fa;
}

extern "C" __global__ void kernel_entry(
    float* out,
    const float* bg,
    const float* fg,
    const float* fa,
    int width,
    int height
) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x +
                    blockIdx.y * blockDim.y * gridDim.x * blockDim.x;
    if (idx < width * height) {
        out[idx] = blend(bg[idx], fg[idx], fa[idx]);
    }
}
