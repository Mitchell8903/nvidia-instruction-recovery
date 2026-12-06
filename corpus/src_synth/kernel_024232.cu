// task: Catmull-Rom 1D spline interpolation (double)
// injection_type: safe

#include <cuda_runtime.h>

// args:   x - input double value to interpolate
// bounds: None
// launch: Grid-stride loop; assumes valid index arithmetic
extern "C" __global__ void kernel_entry(double* output, const double* points, int num_points) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_points - 1) {
        double t = idx / (double)(num_points - 2);
        double x0 = points[idx];
        double x1 = points[idx + 1];
        double t2 = t * t;
        double t3 = t2 * t;

        // Catmull-Rom spline formula
        double result = (0.5 * (-x0 + 3.0 * x1 - 3.0 * points[idx + 2] + points[idx + 3]) * t3 +
                          (2.0 * x0 - 5.0 * x1 + 4.0 * points[idx + 2] - points[idx + 3]) * t2 +
                          (-0.5 * x0 + 0.5 * points[idx + 2])) * t;

        output[idx] = result;
    }
}
