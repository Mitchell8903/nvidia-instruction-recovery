// task: Compute a 2D potential energy surface scan (double, batched force calc).
// injection_type: safe

#include <cuda_runtime.h>

// args:   x - double* input array of coordinates
//         y - double* input array of coordinates
// bounds: x and y are arrays of size width * height
// launch: gridDim.x = width, blockDim.x = 1, gridDim.y = height, blockDim.y = 1

extern "C" __global__ void kernel_entry(double* x, double* y, double* potential) {
    int idx = blockIdx.x + threadIdx.x;
    int idy = blockIdx.y + threadIdx.y;

    if (idx < gridDim.x && idy < gridDim.y) {
        double x_val = x[idy * gridDim.x + idx];
        double y_val = y[idy * gridDim.x + idx];

        // Example potential energy calculation
        double r_squared = x_val * x_val + y_val * y_val;
        potential[idy * gridDim.x + idx] = -1.0 / (4.0 * M_PI * r_squared);
    }
}
