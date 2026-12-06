// task: 2D FDM with L1 cache hint for neighbors (double)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   u - input double array, du - output double array
// bounds: width > 0, height > 0
// launch: gridDim.x * blockDim.x >= width, gridDim.y * blockDim.y >= height

extern "C" __global__ void kernel_entry(double* u, double* du, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < 0 || x >= width || y < 0 || y >= height) return;

    __shared__ double s_u[3][3];

    int idx = y * width + x;
    int offset = width;

    // Load neighbors with L1 cache hint
    if (x > 0 && y > 0) s_u[1][1] = u[idx];
    if (x > 0) s_u[2][1] = __ldca(&u[idx + offset]); // OOB read here: access out of bounds
    if (y > 0) s_u[1][2] = __ldca(&u[idx + 1]);

    __syncthreads();

    // Compute derivative
    double dx = s_u[0][1] - s_u[2][1];
    double dy = s_u[1][0] - s_u[1][2];

    du[idx] = dx * dy;
}
