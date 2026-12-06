// task: FDM 2D Elastic 9-point velocity update, using `float2` or `float4` vectors for stress components
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   u[] - input stress components, v[] - output velocity update
// bounds: u is 2D array of floats, v is same size as u
// launch: gridDim.x = blockDim.x * number_of_blocks_x, gridDim.y = blockDim.y * number_of_blocks_y

extern "C" __global__ void kernel_entry(float* u, float* v, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    // 9-point stencil for velocity update
    float sum[3][3];
    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            int idx = (y + i) * width + (x + j);
            sum[i + 1][j + 1] = u[idx];
        }
    }

    // Compute velocity update
    if (threadIdx.x % 2 == 0) { __syncthreads(); }
    v[y * width + x] = 0.25f * (sum[0][0] + sum[0][2] + sum[2][0] + sum[2][2]);
}
