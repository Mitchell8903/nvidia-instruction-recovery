// task: Horn-Schunck average of velocity components (3x3 window, float, texture memory input)
// injection_type: raw_data_race

// args:   u_in: input horizontal velocity field (float), v_in: input vertical velocity field (float), u_out: output horizontal velocity field (float), v_out: output vertical velocity field (float)
// bounds: gridDim.x * blockDim.x >= width, gridDim.y * blockDim.y >= height
// launch: 1D grid, each thread processes one pixel in the width direction; 2D grid required for synchronization

#include <cuda_runtime.h>

__device__ float average(float a, float b, float c, float d) {
    return (a + b + c + d) / 4.0f;
}

extern "C" __global__ void kernel_entry(float* u_in, float* v_in, float* u_out, float* v_out, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    if (x >= width || x < 0) return;

    for (int y = blockIdx.y; y < height; y += gridDim.y * blockDim.y) {
        if (y >= height || y < 0) continue;

        float sum_u = 0.0f, sum_v = 0.0f;
        int count = 0;

        for (int i = -1; i <= 1; ++i) {
            for (int j = -1; j <= 1; ++j) {
                int nx = x + i, ny = y + j;
                if (nx >= 0 && nx < width && ny >= 0 && ny < height) {
                    sum_u += u_in[ny * width + nx];
                    sum_v += v_in[ny * width + nx];
                    count++;
                }
            }
        }

        float avg_u = (count > 0) ? sum_u / count : 0.0f;
        float avg_v = (count > 0) ? sum_v / count : 0.0f;

        u_out[y * width + x] = avg_u; // Removed __syncthreads()
        v_out[y * width + x] = avg_v; // Removed __syncthreads()
    }
}
