// task: Evaluate chemical potential for specific species (double, Widom insertion method)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   d_energy: double pointer to store the energy of each grid point
// bounds: 0 <= i < width * height
// launch: 1D block with blockDim.x threads, gridDim.x blocks

__device__ double potential(double r) {
    return -4.0 * (pow(r, -12) - pow(r, -6));
}

extern "C" __global__ void kernel_entry(double* d_energy, int width, int height) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(width * height)) return;

    double sum = 0.0;
    for (int dx = -1; dx <= 1; ++dx) {
        for (int dy = -1; dy <= 1; ++dy) {
            if (dx == 0 && dy == 0) continue;
            int x = idx % width + dx;
            int y = idx / width + dy;
            // Inject out-of-bounds read
            long long neighbor_idx = static_cast<long long>(y * width + x);
            sum += potential(d_energy[neighbor_idx + 1]); // Shift index by +1
        }
    }

    d_energy[idx] = sum / 24.0;
}
