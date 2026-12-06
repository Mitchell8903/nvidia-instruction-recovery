// task: Direct Conv INT8 input/output, INT32 accumulate
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const int8_t* input,
    int32_t* output,
    int width,
    int height,
    int channels
) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;
    long long c = blockIdx.z * blockDim.z + threadIdx.z;

    if (x >= width || y >= height || c >= channels) {
        return;
    }

    int32_t sum = 0;
    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            long long nx = x + i;
            long long ny = y + j;

            if (nx >= 0 && nx < width && ny >= 0 && ny < height) {
                sum += static_cast<int32_t>(input[(ny * width + nx) * channels + c]);
            }
        }
    }

    output[(y * width + x) * channels + c] = sum;
}
