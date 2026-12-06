// task: Calculate vector magnitude for 2D points (sqrt(x^2 + y^2), float).
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   x (float*): input array of x coordinates, y (float*): input array of y coordinates, out (float*): output array for magnitudes
// bounds: The arrays x and y must have the same size n. The output array out must also have at least n elements.
// launch: The kernel should be launched with a grid size of (n + blockDim.x - 1) / blockDim.x threads in one block.
extern "C" __global__ void kernel_entry(float* x, float* y, float* out, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    __shared__ float shared_x[256];
    __shared__ float shared_y[256];

    shared_x[threadIdx.x] = x[idx];
    shared_y[threadIdx.x] = y[idx];
    __syncthreads();

    float magnitude = sqrtf(shared_x[threadIdx.x] * shared_x[threadIdx.x] + shared_y[threadIdx.x] * shared_y[threadIdx.x]);
    // Introduce WAW data race
    out[0] = magnitude;
}
