// task: 2D FDM for Helmholtz equation (float complex)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   in[width*height], out[width*height], width, height, alpha, beta
// bounds: width > 0, height > 0, alpha >= 0, beta >= 0
// launch: grid-stride loop, block size (16x16) recommended
extern "C" __global__ void kernel_entry(float2* in, float2* out, int width, int height, float alpha, float beta) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        long long idx = static_cast<long long>(y) * width + x;

        out[idx].x = in[idx].x - alpha * in[idx - 1].x; // WAW race introduced here
        out[idx].y = in[idx].y - alpha * in[idx - width].y; // WAW race introduced here

        if (x > 0) out[idx].x -= alpha * in[idx + 1].x;
        if (x < width - 1) out[idx].x -= alpha * in[idx + 1].x;
        if (y > 0) out[idx].y -= alpha * in[idx + width].y;
        if (y < height - 1) out[idx].y -= alpha * in[idx + width].y;

        out[idx] = make_float2(out[idx].x / (1.0f + beta), out[idx].y / (1.0f + beta));
    }
}
