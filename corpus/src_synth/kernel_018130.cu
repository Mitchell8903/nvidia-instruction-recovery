// task: Compute image gradient direction (half, using atan2f, shared memory)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   src: input image data, width: image width, height: image height, dst: output gradient direction data
// bounds: 0 <= x < width, 0 <= y < height
// launch: (width + 15) / 16, (height + 15) / 16, 1

__device__ float atan2f_safe(float y, float x) {
    if (x == 0.0f) return y > 0.0f ? __float_as_int(1.5707963267948966f) : -__float_as_int(1.5707963267948966f);
    return atan2f(y, x);
}

extern "C" __global__ void kernel_entry(const float* src, int width, int height, float* dst) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    const int idx = y * width + x;
    float gx = 0.0f, gy = 0.0f;

    __shared__ float sx[3][3];

    sx[1][1] = src[idx];
    if (x > 0) sx[1][0] = src[idx - 1];
    if (y > 0) sx[0][1] = src[idx - width];
    if (x < width - 1) sx[1][2] = src[idx + 1]; // Remove syncthreads() here
    if (y < height - 1) sx[2][1] = src[idx + width];

    __syncthreads();

    if (x > 0 && x < width - 1 && y > 0 && y < height - 1) {
        gx = sx[1][2] - sx[1][0]; // Read before write
        gy = sx[2][1] - sx[0][1];
    }

    dst[idx] = atan2f_safe(gy, gx);
}
