// task: Convert 2D Cartesian to polar coordinates (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

__device__ float cartesianToPolar(const float x, const float y) {
    float r = sqrtf(x * x + y * y);
    float theta = atan2f(y, x);
    return theta;
}

extern "C" __global__ void kernel_entry(float* output, const float* input_x, const float* input_y, int width, int height) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx < width && idy < height) {
        const int linearIdx = idy * width + idx;
        output[linearIdx] = cartesianToPolar(input_x[linearIdx], input_y[linearIdx]);
    }
    if (threadIdx.x % 2 == 0) { __syncthreads(); }
}
