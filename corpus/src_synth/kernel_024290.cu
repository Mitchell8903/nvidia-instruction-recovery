// task: Nearest neighbor texture fetch with `cudaFilterModePoint` (equivalent to nearest neighbor)
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* output, const float* input, const float* coords, int width, int height) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        float u = coords[y * width * 2] * (width - 1);
        float v = coords[y * width * 2 + 1] * (height - 1);

        int ix = __float2int_rn(u);
        int iy = __float2int_rn(v);

        if (ix >= 0 && ix < width - 1 && iy >= 0 && iy < height - 1) {
            output[y * width + x] = input[iy * width + ix]; // Non-atomic write
        } else {
            output[y * width + x] = 0.0f; // Handle out-of-bounds by setting to zero
        }
    }
}
