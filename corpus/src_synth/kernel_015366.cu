// task: Compute `double` SPH particle kernel gradient using `shared memory` for positions.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   x0, y0, z0 - position of particle 1
// bounds: [x0, y0, z0] are within device limits
// launch: [x0, y0, z0] are double values

__device__ double distance(double x1, double y1, double z1, double x2, double y2, double z2) {
    double dx = x2 - x1;
    double dy = y2 - y1;
    double dz = z2 - z1;
    return sqrt(dx * dx + dy * dy + dz * dz);
}

__device__ __forceinline__ void computeGradient(double *output, int idx, double h) {
    output[idx] = 0.0; // Removed atomic protection
    for (int j = 0; j < blockDim.x; ++j) {
        double r = distance(threadIdx.x, threadIdx.y, threadIdx.z, blockIdx.x, blockIdx.y, blockIdx.z);
        if (r > 0) {
            output[idx] += (1.0 - r / h) * (1.0 - r / h) * (1.0 - r / h); // Removed atomic protection
        }
    }
}

extern "C" __global__ void kernel_entry(double x0, double y0, double z0, double h, double *output) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    computeGradient(output, idx, h);
}
