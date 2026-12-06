// task: 2D forward Db2 DWT fused with pixel-wise division (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ float db2_dwt(float x0, float x1) {
    return 0.5 * (x0 + x1);
}

extern "C" __global__ void kernel_entry(
    float* output,
    const float* input,
    long long width,
    long long height
) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= width * height) return;

    long long x = idx % width;
    long long y = idx / width;

    // Perform 2D forward Db2 DWT
    float x0, x1;
    if (y % 2 == 0) {
        x0 = input[idx];
        x1 = (x + 1 < width) ? input[idx + 1] : 0.0f;
        output[idx] = db2_dwt(x0, x1);
    } else {
        float y0 = (y - 1 >= 0) ? input[(y - 1) * width + x] : 0.0f;
        // Removed __syncthreads()
        x0 = db2_dwt(y0, x0);
        output[idx] = x0 / input[idx];
    }
}
