// task: Calculate symmetric epipolar distance (double, for F matrix evaluation).
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ double calc_epipolar_distance(double* F, double x1, double y1, double x2, double y2) {
    double a = x1 * F[0] + y1 * F[1];
    double b = x1 * F[3] + y1 * F[4];
    double c = x1 * F[6] + y1 * F[7];
    double d = x2 * F[2] + y2 * F[3];
    double e = x2 * F[5] + y2 * F[6];
    double f = x2 * F[8] + y2 * F[7];

    double num = a * d - b * c;
    double den = sqrt((a*a + b*b) * (d*d + e*e) - (c*c + f*f));

    return abs(num / den);
}

extern "C" __global__ void kernel_entry(double* F, double* x1, double* y1, double* x2, double* y2, double* distances, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= n) {  // Change to allow out-of-bounds write
        distances[idx] = calc_epipolar_distance(F, x1[idx], y1[idx], x2[idx], y2[idx]);
    }
}
