// task: Inverse Quadratic Interpolation for double, providing a custom function for error calculation
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   x1, x2, x3 - Points for interpolation; y1, y2, y3 - Function values at the points
// bounds: None
// launch: Any grid/block size is valid
extern "C" __global__ void kernel_entry(double *x1, double *x2, double *x3, double *y1, double *y2, double *y3, double *result) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return;

    // Shared memory for intermediate results
    __shared__ double sx[3];
    sx[threadIdx.x] = x1[idx % gridDim.x * blockDim.x + threadIdx.x];
    sx[blockDim.x + threadIdx.x] = y1[idx % gridDim.x * blockDim.x + threadIdx.x];  // out of bounds write here
    sx[2 * blockDim.x + threadIdx.x] = x2[idx % gridDim.x * blockDim.x + threadIdx.x];
    sx[3 * blockDim.x + threadIdx.x] = y2[idx % gridDim.x * blockDim.x + threadIdx.x];
    sx[4 * blockDim.x + threadIdx.x] = x3[idx % gridDim.x * blockDim.x + threadIdx.x];
    sx[5 * blockDim.x + threadIdx.x] = y3[idx % gridDim.x * blockDim.x + threadIdx.x];

    __syncthreads();

    // Inverse quadratic interpolation
    double s1 = sx[blockDim.x + idx % (gridDim.x * blockDim.x)];
    double s2 = sx[3 * blockDim.x + idx % (gridDim.x * blockDim.x)];
    double s3 = sx[5 * blockDim.x + idx % (gridDim.x * blockDim.x)];

    double u = 1.0 / ((s1 - s2) * (s1 - s3));
    double v = 1.0 / ((s2 - s1) * (s2 - s3));
    double w = 1.0 / ((s3 - s1) * (s3 - s2));

    double result_value = u * sx[idx % (gridDim.x * blockDim.x)] + v * sx[2 * blockDim.x + idx % (gridDim.x * blockDim.x)] + w * sx[4 * blockDim.x + idx % (gridDim.x * blockDim.x)];

    result[idx] = result_value;
}
