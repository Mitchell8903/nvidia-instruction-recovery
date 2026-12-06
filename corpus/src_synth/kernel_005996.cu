// task: Batched computation of point coordinates from x-coordinate for Weierstrass curve.
// injection_type: safe

// args:   coords_out (output coordinates), x_coords (input x-coordinates), batch_size (number of points)
// bounds: 0 <= i < batch_size, -10.0 <= x_coords[i] <= 10.0
// launch: grid-stride loop over i

#include <cuda_runtime.h>

__device__ double weierstrass(double x) {
    const int n = 20;
    const double a = 0.5;
    const double b = 3.0;
    double sum = 0.0;
    for (int k = 0; k < n; ++k) {
        sum += cos(b * pow(a, k) * x);
    }
    return sum / n;
}

extern "C" __global__ void kernel_entry(double* coords_out, const double* x_coords, int batch_size) {
    long long i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < static_cast<long long>(batch_size)) {
        coords_out[i] = weierstrass(x_coords[i]);
    }
}
