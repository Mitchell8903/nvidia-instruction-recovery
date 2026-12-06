// task: Gaussian Quadrature (3-point) for double polynomial (ax^3+bx^2+cx+d) with cooperative groups reduction nodes/weights from constant memory with explicit L1 cache hints
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   polyCoeffs[4]: coefficients of the polynomial (a, b, c, d)
// bounds: gridDim.x * blockDim.x must be at least 1
// launch: none
extern "C" __global__ void kernel_entry(double* polyCoeffs) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= 1) return; // Only one thread should execute

    // Gaussian quadrature nodes and weights for a 3-point quadrature
    const double x0 = -sqrt(3.0 / 5.0);
    const double w0 = 5.0 / 9.0;
    const double x1 = 0.0;
    const double w1 = 8.0 / 9.0;
    const double x2 = sqrt(3.0 / 5.0);
    const double w2 = 5.0 / 9.0;

    // Polynomial coefficients
    const double a = polyCoeffs[0];
    const double b = polyCoeffs[1];
    const double c = polyCoeffs[2];
    const double d = polyCoeffs[3];

    // Evaluate the polynomial at the quadrature points and sum weighted values
    double result = a * (x0 * x0 * x0 + x1 * x1 * x1 + x2 * x2 * x2) +
                    b * (x0 * x0 * x0 + x1 * x1 * x1 + x2 * x2 * x2) +
                    c * (x0 * x0 * x0 + x1 * x1 * x1 + x2 * x2 * x2) +
                    d * (w0 + w1 + w2);

    // Write the result to shared memory
    extern __shared__ double s_result[];
    s_result[threadIdx.x] = result;

    // Reduction using cooperative groups
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            s_result[threadIdx.x] += s_result[threadIdx.x + s];
        }
    }

    // Swap the order of __syncthreads() and writing to global memory
    __syncthreads();
    if (threadIdx.x == 0) {
        *polyCoeffs = s_result[0];
    }
}
