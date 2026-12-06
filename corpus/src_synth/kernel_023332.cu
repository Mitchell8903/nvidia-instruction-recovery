// task: Batched Trapezoidal Rule for double Lorentzian function (1/(1+x^2)) for batched intervals, storing results in global memory
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ double lorentzian(double x) {
    return 1.0 / (1.0 + x * x);
}

extern "C" __global__ void kernel_entry(int n, const double* x_min, const double* x_max, const int* num_points, double* results) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    int start_idx = idx * 4; // Each thread processes 4 intervals
    for (int i = 0; i < 4 && start_idx + i < n * 4; ++i) {
        long long interval_idx = start_idx + i;
        double x1 = x_min[interval_idx];
        double x2 = x_max[interval_idx];
        int points = num_points[interval_idx];

        if (points <= 2) {
            results[interval_idx] = 0.5 * (lorentzian(x1) + lorentzian(x2));
        } else {
            double sum = lorentzian(x1);
            for (int j = 1; j < points - 1; ++j) {
                sum += 2 * lorentzian(x1 + (x2 - x1) * j / (points - 1));
            }
            results[interval_idx] = ((x2 - x1) / (2.0 * (points - 1))) * sum;
        }
    }
}
