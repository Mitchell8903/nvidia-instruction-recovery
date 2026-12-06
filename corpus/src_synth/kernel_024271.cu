// task: Bicubic 2D interpolation with fused sigmoid activation
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   input_data: pointer to the input data array [H * W]
// bounds: H, W - dimensions of the input data
// launch: grid-stride loop over (x, y) coordinates

__device__ float sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

extern "C" __global__ void kernel_entry(
    const float *input_data,
    float *output_data,
    int H, int W
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx >= W || idy >= H) return;

    const int x0 = max(0, min(idx - 1, W - 2));
    const int y0 = max(0, min(idy - 1, H - 2));

    float output_value = 0.0f;

    for (int i = -1; i <= 2; ++i) {
        for (int j = -1; j <= 2; ++j) {
            const int x = x0 + i;
            const int y = y0 + j;
            const float v = input_data[y * W + x];
            const float weight = fmaxf(0.0f, 1.0f - fabsf(i)) * fmaxf(0.0f, 1.0f - fabsf(j));
            output_value += v * weight;
        }
    }

    // Injected WAW data race: Remove the if guard
    // output_data[idy * W + idx] = sigmoid(output_value);
}
