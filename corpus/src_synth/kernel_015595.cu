// task: Update `float` soil temperature profile using an explicit finite difference scheme.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   d_temp: output temperature profile array (float)
// bounds: 0 <= i < nx, 0 <= j < ny, 0 <= k < nz
// launch: grid size (nx/32, ny/32, nz), block size (32, 32, 1)

extern "C" __global__ void kernel_entry(float *d_temp, int nx, int ny, int nz) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int j = blockIdx.y * blockDim.y + threadIdx.y;

    if (i >= nx || j >= ny || threadIdx.z != 0) return;

    __shared__ float s_temp[32][32];

    // Load data into shared memory
    s_temp[threadIdx.x][threadIdx.y] = d_temp[i + j * nx];
    __syncthreads();

    if (i > 0 && i < nx - 1 && j > 0 && j < ny - 1) {
        float laplacian = -4.0f * s_temp[threadIdx.x][threadIdx.y] +
                           s_temp[threadIdx.x + 1][threadIdx.y] +
                           s_temp[threadIdx.x - 1][threadIdx.y] +
                           s_temp[threadIdx.x][threadIdx.y + 1] +
                           s_temp[threadIdx.x][threadIdx.y - 1];

        d_temp[i + j * nx] += laplacian * 0.01f; // Diffusion coefficient
    }

    if (threadIdx.x < 16) {
        __syncthreads(); // Introduce barrier divergence
    }
}
