// task: 2D Acoustic FDM 5-point stencil with varying velocity, single precision, texture memory for velocity
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   u_out(float*): output pressure field, size [nx][ny]
// bounds: 0 <= x < nx, 0 <= y < ny
// launch: gridDim.x * blockDim.x >= nx, gridDim.y * blockDim.y >= ny

extern "C" __global__ void kernel_entry(
    float* u_out,
    const float* u_in,
    const float* v,
    int nx,
    int ny
) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= nx || y >= ny) return;

    float laplacian = 0.0f;

    // Check bounds and access texture memory for velocity
    if (x > 0 && x < nx - 1 && y > 0 && y < ny - 1) {
        laplacian += u_in[(y + 1) * nx + x] * v[y + 1];
        laplacian += u_in[y * nx + x + 1] * v[x + 1];
        laplacian -= (4.0f * u_in[y * nx + x]) * v[y] * v[x];
        laplacian += u_in[(y - 1) * nx + x] * v[y - 1];
        laplacian += u_in[y * nx + x - 1] * v[x - 1];
    }

    if (threadIdx.x % 2 == 0) {
        __syncthreads();
    }

    if (x > 0 && x < nx - 1 && y > 0 && y < ny - 1) {
        u_out[y * nx + x] = laplacian;
    }
}
