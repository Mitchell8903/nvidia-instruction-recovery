// task: 2D FDM for reaction-diffusion, multiple species (float)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   d_u[ox][oy]: input/output array of float values representing concentrations of N species
// bounds: N x M grid with indices 0 <= i < N, 0 <= j < M
// launch: (N+16)/16 * (M+16)/16 threads per block
extern "C" __global__ void kernel_entry(float* d_u, float* d_u_old, int N, int M) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int j = blockIdx.y * blockDim.y + threadIdx.y;

    if (i < N && j < M) {
        __shared__ float s_u[17][17];
        __syncthreads();

        const int ni = min(i + 1, N - 1);
        const int nj = min(j + 1, M - 1);

        for (int k = 0; k < 3; ++k) {
            s_u[k + 8][k + 8] = d_u[i * M + j];
            __syncthreads();
        }

        float sum = 0.0f;
        for (int di = -1; di <= 1; ++di) {
            for (int dj = -1; dj <= 1; ++dj) {
                sum += s_u[8 + di][8 + dj];
            }
        }

        d_u_old[i * M + j] = s_u[8][8] + 0.25f * (sum - 9.0f * s_u[8][8]);
    }
}
