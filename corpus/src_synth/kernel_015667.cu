// task: Calculate `double` atmospheric vertical velocity from omega equation on pressure coordinates.
// injection_type: safe

#include <cuda_runtime.h>

// args:   p: double pointer to input pressure levels (p[0] = surface, p[N-1] = top-of-atmosphere)
//         theta: double pointer to input potential temperature at each level
//         omega: double pointer to output vertical velocity at each level
// bounds: p and theta must have the same length N
// launch: gridDim.x * blockDim.x >= N, where N is the number of pressure levels

extern "C" __global__ void kernel_entry(double* p, double* theta, double* omega) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int N = 1024; // Maximum number of pressure levels, adjust as needed

    if (idx < N - 1) {
        const double dpdz = (p[idx + 1] - p[idx]) / (p[idx] + p[idx + 1]);
        const double dthetadz = (theta[idx + 1] - theta[idx]) / (p[idx] + p[idx + 1]);
        omega[idx] = -dpdz * (dthetadz / theta[idx]);
    } else {
        omega[idx] = 0.0; // Top-of-atmosphere is set to zero
    }
}
