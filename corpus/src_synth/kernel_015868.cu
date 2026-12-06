// task: Interpolate `double` atmospheric wind shear to model layers.
// injection_type: safe

#include <cuda_runtime.h>

// args:   double *windShear: input array of wind shear values
// bounds: windShear is at least length N
// launch: gridDim.x * blockDim.x >= N

extern "C" __global__ void kernel_entry(double *windShear, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < N - 1) {
        double x0 = windShear[idx];
        double x1 = windShear[idx + 1];

        // Interpolate linearly between x0 and x1
        double interpolatedValue = 0.5 * (x0 + x1);

        windShear[idx] = interpolatedValue;
    }
}
