// task: Muller's method for double, when initial guesses are clustered
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(double* p, int n, double* result) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n - 2) return;

    double x0 = p[idx];
    double x1 = p[idx + 1];
    double x2 = p[idx + 2];

    __shared__ double s_x0, s_x1, s_x2;
    s_x0 = x0; s_x1 = x1; s_x2 = x2;

    const int MAX_ITER = 100;
    for (int iter = 0; iter < MAX_ITER; ++iter) {
        double h1 = s_x1 - s_x0;
        double h2 = s_x2 - s_x1;
        double a = ((s_x2 - s_x1) / h2 - (s_x1 - s_x0) / h1) / h2;
        double b = ((s_x2 - s_x0) * h2 / (h1 * h2) + (s_x1 - s_x0) * h2 / (h1 * h2)) / 2.0;
        double c = s_x2;

        if (fabs(a) < 1e-14) {
            result[idx] = x2; // Linear case
            return;
        }

        double disc = b * b - 4 * a * c;
        if (disc < 0) {
            result[idx] = x2; // No real roots, take the last point
            return;
        }

        double sqrt_disc = sqrt(disc);
        double root1 = (-b + sqrt_disc) / (2 * a);
        double root2 = (-b - sqrt_disc) / (2 * a);

        if (fabs(root1 - s_x0) < fabs(root2 - s_x0)) {
            x0 = s_x0;
            x1 = s_x1;
            x2 = x2 + h1 * root1;
        } else {
            x0 = s_x0;
            x1 = s_x2;
            x2 = x2 + h2 * root2;
        }

        __shared__ double s_x0_new, s_x1_new, s_x2_new;
        s_x0_new = x0; s_x1_new = x1; s_x2_new = x2;

        if (fabs(s_x2_new - s_x2) < 1e-14) {
            result[idx] = s_x2_new;
            return;
        }

        s_x0 = s_x0_new; s_x1 = s_x1_new; s_x2 = s_x2_new;
    }

    result[idx] = x2; // Maximum iterations reached
}
