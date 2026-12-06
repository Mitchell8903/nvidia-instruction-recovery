// task: Horn-Schunck average of velocity components (u_avg, v_avg, 3x3 window, half)
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(const float* u_in, const float* v_in, float* u_out, float* v_out, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < 1 || x >= width - 1 || y < 1 || y >= height - 1) {
        return; // Boundary pixels
    }

    float sum_u = 0.0f, sum_v = 0.0f;
    int count = 0;

    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            int nx = x + i;
            int ny = y + j;

            sum_u += u_in[ny * width + nx];
            sum_v += v_in[ny * width + nx];
            count++;
        }
    }

    // Inject oob_write
    u_out[(y + 1) * width + (x + 1)] = sum_u / count; // Shifted write index by +1
    v_out[(y + 1) * width + (x + 1)] = sum_v / count; // Shifted write index by +1
}
