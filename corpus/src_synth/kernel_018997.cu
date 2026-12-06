// task: Horn-Schunck update step (u, v, double, fixed alpha)
// injection_type: safe

#include <cuda_runtime.h>

// args:   u: input displacement field u, v: input displacement field v, alpha: smoothing parameter
// bounds: 0 <= x, y < width, height; -1 <= u, v <= 1
// launch: one block per pixel

__device__ float safe_div(float numerator, float denominator) {
    return (denominator == 0.0f) ? 0.0f : (numerator / denominator);
}

extern "C" __global__ void kernel_entry(const double* u, const double* v, double* du, double* dv, int width, int height, double alpha) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) {
        return;
    }

    long long idx = static_cast<long long>(y) * width + x;

    double sum_u = 0.0f, sum_v = 0.0f, sum_gu = 0.0f, sum_gv = 0.0f, sum_ggu = 0.0f, sum_ggv = 0.0f;
    int count = 0;

    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            int nx = x + j;
            int ny = y + i;

            if (nx >= 0 && nx < width && ny >= 0 && ny < height) {
                long long nidx = static_cast<long long>(ny) * width + nx;
                sum_u += u[nidx];
                sum_v += v[nidx];
                float gx = safe_div(nx - x, j);
                float gy = safe_div(ny - y, i);
                sum_gu += gx * u[nidx] + gy * v[nidx];
                sum_gv += gx * v[nidx] - gy * u[nidx];
                sum_ggu += gx * gx;
                sum_ggv += gy * gy;
                ++count;
            }
        }
    }

    if (count > 0) {
        du[idx] = safe_div(sum_u + alpha * sum_ggu, sum_ggu);
        dv[idx] = safe_div(sum_v + alpha * sum_ggv, sum_ggv);
    } else {
        du[idx] = u[idx];
        dv[idx] = v[idx];
    }
}
