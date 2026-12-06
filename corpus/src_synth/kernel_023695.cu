// task: 2D FDM for reaction-diffusion with coupled equations (float)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   in : input data (2D array), out: output data (2D array), N: size of the grid, dt: time step, dx: spatial step
// bounds: 0 <= i < N, 0 <= j < N
// launch: 1 block per row, threads per block = block size

extern "C" __global__ void kernel_entry(float* in, float* out, int N, float dt, float dx) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y;

    if (i >= N || j >= N) return;

    __shared__ float s_in[16][16];

    // Load data into shared memory
    int ix = i / 16, iy = j / 16;
    int tx = threadIdx.x % 16, ty = threadIdx.y % 16;
    s_in[iy][tx] = (i < N && j < N) ? in[j * N + i] : 0.0f;

    __syncthreads();

    // Compute reaction-diffusion update
    float laplacian = 0.0f;
    if (i > 0) laplacian += s_in[ty][tx];
    if (i < N - 1) laplacian += s_in[ty][tx + 1];
    if (j > 0) laplacian += s_in[ty][tx];
    if (j < N - 1) laplacian += s_in[ty + 1][tx];

    out[j * N + i] = in[j * N + i] + dt * (s_in[ty][tx] * laplacian); // Reaction-diffusion equation

    out[j * N + i + 1] = 0.0f; // Out-of-bounds write
}
