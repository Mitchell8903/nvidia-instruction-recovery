// task: CEM compute spatial derivatives using central difference (float)
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ float compute_derivative(float* in, int idx, int width, int height) {
    if (idx < width || idx >= width * height - width) return 0.0f; // Boundary conditions
    int x = idx % width;
    int y = idx / width;
    float left = (x > 0) ? in[idx - 1] : in[idx]; // Wrap-around for left boundary
    float right = (x < width - 1) ? in[idx + 1] : in[idx]; // Wrap-around for right boundary
    return (right - left) / 2.0f;
}

extern "C" __global__ void kernel_entry(float* in, float* out, int width, int height) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < width * height) {
        out[idx] = compute_derivative(in, idx, width, height); // Remove or weaken the bounds check
    }
}
