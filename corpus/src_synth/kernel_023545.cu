// task: 2D FVM flux calculation using Godunov scheme (float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   u: input velocity field, p: pressure field, f: output flux field
// bounds: u and p are of size width x height, and f is of size 2*width - 1 x height
// launch: grid.x = (width + 7) / 8, grid.y = height, block.x = 8, block.y = 1

extern "C" __global__ void kernel_entry(float* u, float* p, float* f) {
    int width = blockDim.x * gridDim.x;
    int height = blockDim.y * gridDim.y;
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    __shared__ float s_u[8][2];
    __shared__ float s_p[8][2];

    int idx = 2 * x - 1 + 2 * threadIdx.x;
    s_u[threadIdx.x][0] = u[idx + 0 * width + y]; // OOB read here
    s_u[threadIdx.x][1] = u[idx + 1 * width + y];
    s_p[threadIdx.x][0] = p[idx + 0 * width + y];
    s_p[threadIdx.x][1] = p[idx + 1 * width + y];

    __syncthreads();

    if (x > 0 && x < width - 1) {
        float u_left = s_u[0][0];
        float u_right = s_u[1][1];
        float p_left = s_p[0][0];
        float p_right = s_p[1][1];

        // Godunov scheme flux calculation
        float flux = (p_left + p_right) * 0.5f - 0.5f * (u_right - u_left) * (p_right - p_left);

        f[idx + y * (2 * width - 1)] = flux;
    }
}
