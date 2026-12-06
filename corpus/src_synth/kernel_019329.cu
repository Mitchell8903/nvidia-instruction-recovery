// task: Compute image gradient magnitudes (float, from X and Y gradients)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   in_x_grads: input X gradients, in_y_grads: input Y gradients, out_magnitudes: output gradient magnitudes
// bounds: assume each dimension is at least 2
// launch: grid-stride loop required for memory safety

__device__ float magnitude(float dx, float dy) {
    return sqrtf(dx * dx + dy * dy);
}

extern "C" __global__ void kernel_entry(const float* in_x_grads, const float* in_y_grads, float* out_magnitudes, int width, int height) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    long long idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx >= width || idy >= height - 1) return; // Bounds check

    float dx = in_x_grads[idx];
    float dy = in_y_grads[idx];

    out_magnitudes[idx] = magnitude(dx, dy); // Removed __syncthreads()

    __syncthreads(); // Added here
}
