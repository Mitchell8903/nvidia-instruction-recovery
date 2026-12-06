// task: Calibrate local volatility surface (double, Dupire's equation, finite differences per point)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   data: input double array of prices, size: int, T: double, r: double, sigma: double, output: double array to store local volatilities
// bounds: size > 0, T > 0, r >= 0, sigma >= 0
// launch: grid stride loop

__device__ double dupire(double C1, double C2, double C3, double C4) {
    return sqrt((C1 * C4 - C2 * C3) / (2.0 * C2));
}

extern "C" __global__ void kernel_entry(double* data, int size, double T, double r, double sigma, double* output) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    double dx = 1.0 / size;
    double dt = T / (size - 1);
    double dCdx = (data[idx + 1] - data[idx - 1]) / (2.0 * dx);
    double d2Cdx2 = (data[idx + 1] - 2.0 * data[idx] + data[idx - 1]) / (dx * dx);

    double C1 = exp(-r * dt) * (data[idx + 1] - data[idx]);
    double C2 = 0.5 * r * dt * data[idx];
    double C3 = dCdx;
    double C4 = 0.5 * dt * (d2Cdx2 + sigma * sigma);

    output[idx] = dupire(C1, C2, C3, C4);
}
