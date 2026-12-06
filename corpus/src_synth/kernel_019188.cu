// task: Compute optical flow magnitude and direction in parallel (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(const float* u, const float* v, float* mag, float* dir, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) {
        return;
    }

    long long idx = static_cast<long long>(y) * width + x;

    float u_val = u[idx];
    float v_val = v[idx];

    __syncthreads(); // Removed

    mag[idx] = sqrtf(u_val * u_val + v_val * v_val);
    dir[idx] = atan2f(v_val, u_val);

    __syncthreads(); // Added
}
