// task: Compute `float` ocean barotropic stream function.
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ float compute_stream_function(float u, float v, float dx, float dy) {
    return u * dx + v * dy;
}

extern "C" __global__ void kernel_entry(
    const float* u_field,
    const float* v_field,
    float* stream_function,
    int width,
    int height,
    float dx,
    float dy
) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    long long idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idy < height - 1) {
        stream_function[idx + idy * width] = compute_stream_function(
            u_field[idx + idy * width],
            v_field[idx + (idy + 1) * width],
            dx,
            dy
        );
    }
}
