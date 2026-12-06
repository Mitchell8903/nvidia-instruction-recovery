// task: Compute flow potential for each cell (double, P + rho*g*h)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   P - pressure at cell centers (double*), rho - density at cell centers (double*), g - gravity (double), h - height at cell centers (double), flow_potential - output flow potential at cell centers (double*)
// bounds: P, rho, h have size nx * ny; g is a scalar
// launch: 2D grid with block size (16, 16)
extern "C" __global__ void kernel_entry(double* P, double* rho, double g, double* h, double* flow_potential) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int idy = blockIdx.y * blockDim.y + threadIdx.y;

    int nx = gridDim.x * blockDim.x;
    int ny = gridDim.y * blockDim.y;

    // Bounds check
    if (idx >= nx || idy >= ny) {
        return;
    }

    long long linearIdx = static_cast<long long>(idy) * nx + idx;

    double p_center = P[linearIdx];
    double h_center = h[linearIdx];

    flow_potential[linearIdx] = p_center + rho[linearIdx] * g * h_center; // OOB read here
}
