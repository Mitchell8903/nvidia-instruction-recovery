// task: Apply a wall function for turbulence models (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ float wallFunction(float u_turbulent, float y_plus) {
    if (y_plus <= 5.0f) {
        return 11.0f * log(y_plus / 5.0f) - 6.9f;
    } else {
        return (y_plus + 0.85f) * pow(y_plus, -0.2085f);
    }
}

extern "C" __global__ void kernel_entry(
    float* u_turbulent,
    float* y_plus,
    float* u_wall,
    int nx,
    int ny
) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    int idy = threadIdx.y + blockIdx.y * blockDim.y;

    if (idx < nx && idy < ny) {
        int linear_idx = idx + idy * nx;
        float temp = wallFunction(u_turbulent[linear_idx], y_plus[linear_idx]);
        u_wall[linear_idx] = temp;  // Missing __syncthreads() here
    }
}
