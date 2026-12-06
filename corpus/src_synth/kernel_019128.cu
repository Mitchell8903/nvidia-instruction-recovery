// task: Compute optical flow residual error image (L1 norm, float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input0, float* input1, float* output, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) {
        return;
    }

    const int idx0 = (y * width + x) * 2;
    const int idx1 = (y * width + x) * 2 + 1;

    float residual = fabs(input0[idx0] - input1[idx0]) + fabs(input0[idx1] - input1[idx1]);

    // Inject WAW data race by removing the conditional write
    output[y * width + x] = residual; // Original line
    output[y * width + x] = residual + 1.0f; // Added line to cause WAW race
}
