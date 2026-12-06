// task: Apply explicit FDM scheme for Black-Scholes PDE (double, single step).
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(double* prices, double* dividends, double* volatilities, double* rates, double strike, int rows, int cols) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) return;

    const int col = blockIdx.y * blockDim.y + threadIdx.y;
    if (col >= cols) return;

    long long idx = static_cast<long long>(row) * cols + col;

    double S = prices[idx];
    double D = dividends[idx];
    double sigma = volatilities[idx];
    double r = rates[idx];

    double dt = 1.0;
    double dS = sigma * sqrt(dt);
    double dr = r * dt;

    // Swap the order of read and write to introduce a WAR race
    prices[idx] = (S + dS) * exp(-r) - (D + dr) * exp(-r);

    double Sn = S + dS;
    double Dn = D + dr;
    double rn = r + dr;
}
