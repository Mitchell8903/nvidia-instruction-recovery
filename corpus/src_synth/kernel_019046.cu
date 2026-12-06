// task: Image upsampling (float, bilinear, 2x)
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, int inWidth, int inHeight, int outWidth, int outHeight) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= outWidth || y >= outHeight) {
        return;
    }

    float u = static_cast<float>(x) / outWidth * inWidth;
    float v = static_cast<float>(y) / outHeight * inHeight;
    int x1 = static_cast<int>(u);
    int y1 = static_cast<int>(v);
    int x2 = min(x1 + 1, inWidth - 1);
    int y2 = min(y1 + 1, inHeight - 1);

    float u_frac = u - x1;
    float v_frac = v - y1;

    output[y * outWidth + x] = (
        (1 - u_frac) * (1 - v_frac) * input[y1 * inWidth + x1] +
        (u_frac) * (1 - v_frac) * input[y1 * inWidth + x2] +
        (1 - u_frac) * (v_frac) * input[y2 * inWidth + x1] +
        (u_frac) * (v_frac) * input[y2 * inWidth + x2]
    );

    // Injected out-of-bounds write
    output[(y + 1) * outWidth + x] = 0.0f;  // Write one past the allocated range
}
