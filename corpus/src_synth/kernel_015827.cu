// task: Compute 2D `float` horizontal mixing of a passive tracer with constant coefficients.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   u: input data (input), v: velocity in x direction (input), w: velocity in y direction (input), out: output data (output)
// bounds: input and output have dimensions of nx, ny
// launch: gridDim.x * blockDim.x >= nx, gridDim.y * blockDim.y >= ny

__device__ float compute_mixing(float u, float v, float w) {
    return u + 0.5f * (v + w);
}

extern "C" __global__ void kernel_entry(float* u, const float* v, const float* w, float* out, int nx, int ny) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nx * ny) return;

    long long row = idx / nx;
    long long col = idx % nx;

    if (col > 0 && col < nx - 1 && row > 0 && row < ny - 1) {
        out[idx] = compute_mixing(u[idx], v[idx], w[idx]); // Removed __syncthreads()
    } else {
        out[idx] = u[idx];
    }
}
