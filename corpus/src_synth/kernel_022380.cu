// task: Calculate visibility (inverse distance) matrix (double).
// injection_type: oob_write

#include <cuda_runtime.h>

#define BLOCK_SIZE 16

__device__ double calc_distance(double x1, double y1, double z1, double x2, double y2, double z2) {
    return sqrt((x2 - x1) * (x2 - x1) + (y2 - y1) * (y2 - y1) + (z2 - z1) * (z2 - z1));
}

extern "C" __global__ void kernel_entry(double* positions, double* distances, int num_points) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_points) return;

    for (int j = 0; j <= num_points; ++j) { // Modified line to introduce OOB write
        double dx = positions[j * 3 + 0] - positions[idx * 3 + 0];
        double dy = positions[j * 3 + 1] - positions[idx * 3 + 1];
        double dz = positions[j * 3 + 2] - positions[idx * 3 + 2];

        distances[idx * num_points + j] = calc_distance(0, 0, 0, dx, dy, dz);
    }
}
