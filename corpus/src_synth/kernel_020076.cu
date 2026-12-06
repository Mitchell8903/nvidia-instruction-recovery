// task: Compute the electrostatic potential from a multipole expansion (double, vector field).
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   input: pointer to charge distribution data, n: number of charges, r: grid coordinates, output: pointer to potential array
// bounds: input points are within a 3D box defined by the minimum and maximum bounds. r has dimensions (nx, ny, nz)
// launch: can be launched with any grid/block size, but nx, ny, nz must match r's dimensions

__device__ double compute_potential(double charge, const double* pos, const double* r) {
    double dx = pos[0] - r[0];
    double dy = pos[1] - r[1];
    double dz = pos[2] - r[2];
    return charge / (4 * M_PI * sqrt(dx * dx + dy * dy + dz * dz));
}

extern "C" __global__ void kernel_entry(const double* input, int n, const double* r, double* output) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int strideX = gridDim.x * blockDim.x;
    for (long long i = idx; i < n; i += strideX) {
        double potential = 0.0;
        for (int j = 0; j <= n; ++j) { // Remove bounds guard
            double* pos = const_cast<double*>(&input[j * 4]);
            double charge = input[j * 4 + 3];
            potential += compute_potential(charge, pos, &r[i * 3]);
        }
        output[idx] = potential;
    }
}
