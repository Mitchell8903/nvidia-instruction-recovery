// task: Simpson's 3/8 Rule for float Gaussian-like function (exp(-x^2)) with cooperative groups reduction with vector loads
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ float gaussian(float x) {
    return expf(-x * x);
}

extern "C" __global__ void kernel_entry(int n, float* d_x, float* d_y) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;

    long long index = static_cast<long long>(i) * 4;
    if (index + 3 < n) {
        float x0 = d_x[index];
        float y0 = gaussian(x0); // Read y0 before reading x1, x2, and x3

        float x1 = d_x[index + 1];
        float x2 = d_x[index + 2];
        float x3 = d_x[index + 3];

        float y1 = gaussian(x1);
        float y2 = gaussian(x2);
        float y3 = gaussian(x3);

        float result = (3 * (y0 + y3) + 4 * (y1 + y2)) * (x1 - x0) / 8;
        atomicAdd(d_y, result);
    } else {
        while (index < n) {
            d_y[0] += gaussian(d_x[index]) * (d_x[index + 1] - d_x[index]) / 3;
            index++;
        }
    }
}
