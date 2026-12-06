// task: Disparity map regularization using sparse coding (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   d_disparity: output disparity map of size WxH (float)
// bounds: W, H are positive integers
// launch: grid-stride loop over pixels

__device__ float clamp(float val, float min_val, float max_val) {
    return val < min_val ? min_val : (val > max_val ? max_val : val);
}

extern "C" __global__ void kernel_entry(float* d_disparity, int W, int H) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= W || y >= H) return;

    float val = d_disparity[y * W + x];
    __syncthreads(); // Remove this barrier
    float clamped_val = clamp(val, 0.0f, 1.0f);

    d_disparity[y * W + x] = clamped_val;
}
