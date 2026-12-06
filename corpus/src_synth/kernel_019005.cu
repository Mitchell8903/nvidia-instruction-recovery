// task: Horn-Schunck update step for flow components using cooperative groups (float)
// injection_type: oob_write

#include <cuda_runtime.h>
#include <cooperative_groups.h>

__device__ float clamp(float value, float min, float max) {
    return fminf(fmaxf(value, min), max);
}

__device__ float bilinear_interpolation(float* data, int width, long long x, long long y) {
    int xi = (int)x;
    int yi = (int)y;
    float u = x - xi;
    float v = y - yi;

    float q11 = data[(yi + 0) * width + xi + 0];
    float q12 = data[(yi + 0) * width + xi + 1];
    float q21 = data[(yi + 1) * width + xi + 0];
    float q22 = data[(yi + 1) * width + xi + 1];

    return (1 - u) * ((1 - v) * q11 + v * q12) + u * ((1 - v) * q21 + v * q22);
}

extern "C" __global__ void kernel_entry(float* I, float* J, float* u, float* v, float alpha, float beta, int width, int height) {
    cooperative_groups::grid_group g = cooperative_groups::this_grid();
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        float u_new = 0.0f, v_new = 0.0f;
        float sum_weights = 0.0f;

        for (int i = -1; i <= 2; ++i) { // Changed from i <= 1 to i <= 2
            for (int j = -1; j <= 2; ++j) {
                long long nx = x + i;
                long long ny = y + j;

                if (nx >= 0 && nx < width && ny >= 0 && ny < height) {
                    float dx = I[(ny + j) * width + nx] - I[y * width + x];
                    float dy = J[(ny + j) * width + nx] - J[y * width + x];

                    float weight = expf(-alpha * (dx * dx + dy * dy));
                    u_new += weight * (u[ny * width + nx] + i);
                    v_new += weight * (v[ny * width + nx] + j);
                    sum_weights += weight;
                }
            }
        }

        u[y * width + x] = (1 - beta) * u[y * width + x] + (beta / sum_weights) * u_new; // OOB write here
        v[y * width + x] = (1 - beta) * v[y * width + x] + (beta / sum_weights) * v_new;
    }

    g.sync();
}
