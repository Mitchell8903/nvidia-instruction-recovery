// task: Compute `double` atmospheric potential vorticity on a sigma-coordinate grid.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   u: wind velocity in x-direction (float*), v: wind velocity in y-direction (float*), p: pressure (float*), f0: Coriolis parameter (double)
// bounds: u, v, p are 2D arrays with dimensions [ny][nx], f0 is a constant
// launch: grid = [1, (ny+32-1)/32], block = [nx, 32]
extern "C" __global__ void kernel_entry(float* u, float* v, float* p, double f0) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;

    if (i >= blockDim.x || j >= blockDim.y) return;

    __shared__ float sh_u[32][34];
    __shared__ float sh_v[32][34];
    __shared__ float sh_p[32][34];

    // Load data into shared memory
    if (j < 32 && i < blockDim.x) {
        int ji = j + threadIdx.y;
        int ii = i + threadIdx.x;
        sh_u[ji][ii] = u[ji * blockDim.x + ii];
        sh_v[ji][ii] = v[ji * blockDim.x + ii];
        sh_p[ji][ii] = p[ji * blockDim.x + ii];
    }

    __syncthreads();

    // Compute potential vorticity using centered differences
    double omega;
    if (j > 0 && j < blockDim.y - 1 && i > 0 && i < blockDim.x) {
        float dudx = sh_u[j][i] - sh_u[j][i-1];
        float dvdy = sh_v[j+1][i] - sh_v[j-1][i];
        float dpdx = sh_p[j][i] - sh_p[j][i-1];
        float dpdy = sh_p[j+1][i] - sh_p[j-1][i];

        omega = (f0 + dvdy) * sh_u[j][i] - dudx * (f0 + dpdx / 2.0);
    } else {
        omega = 0.0;
    }

    __syncthreads();

    // Store the result (if needed)
    if (j < 32 && i < blockDim.x) {
        // Assuming output array is passed and handled externally
        // u[j * blockDim.x + i] = static_cast<float>(omega);
    }
}
