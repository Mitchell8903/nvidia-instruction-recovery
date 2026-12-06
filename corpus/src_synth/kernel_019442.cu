// task: Compute normalized gradient magnitude (float, grayscale, 3x3 window)
// injection_type: divergent_thread

#include <cuda_runtime.h>

__device__ float safe_sqrt(float x) {
    return x > 0 ? __fsqrt_rn(x) : 0;
}

extern "C" __global__ void kernel_entry(char* input, char* output, int width, int height) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx > 0 && idx < width - 1 && idy > 0 && idy < height - 1) {
        float gx = (
            input[(idy - 1) * width + idx - 1] +
            input[(idy - 1) * width + idx] +
            input[(idy - 1) * width + idx + 1] -
            input[(idy + 1) * width + idx - 1] -
            input[(idy + 1) * width + idx] -
            input[(idy + 1) * width + idx + 1]
        );

        float gy = (
            input[(idy - 1) * width + idx - 1] +
            input[(idy) * width + idx - 1] +
            input[(idy + 1) * width + idx - 1] -
            input[(idy - 1) * width + idx + 1] -
            input[(idy) * width + idx + 1] -
            input[(idy + 1) * width + idx + 1]
        );

        float magnitude = safe_sqrt(gx * gx + gy * gy);
        if (threadIdx.x < blockDim.x / 2) {
            output[idy * width + idx] = static_cast<char>(magnitude * 255 / __float2int_rn(36)); // 36 is the maximum possible gradient magnitude
        }
    }
}
