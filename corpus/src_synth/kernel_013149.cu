// task: Marching Cubes (MC) for float64 precision vertex positions (double3)
// injection_type: oob_read

#include <cuda_runtime.h>

typedef double3 double3;

// Helper function to calculate distance between two points
__device__ inline double dist(double3 p1, double3 p2) {
    return sqrt((p1.x - p2.x) * (p1.x - p2.x) +
                (p1.y - p2.y) * (p1.y - p2.y) +
                (p1.z - p2.z) * (p1.z - p2.z));
}

// Kernel to perform Marching Cubes
extern "C" __global__ void kernel_entry(double* vertices, double* densities,
                                       const int nx, const int ny, const int nz) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nx * ny * nz) return;

    // Convert linear index to 3D coordinates
    int x = idx % nx;
    int y = (idx / nx) % ny;
    int z = idx / (nx * ny);

    // Bounds check for neighbors
    double3 p = {static_cast<double>(x), static_cast<double>(y), static_cast<double>(z)};
    double d = densities[idx];

    double3 q[8] = {
        {p.x - 1, p.y - 1, p.z - 1}, {p.x + 1, p.y - 1, p.z - 1},
        {p.x - 1, p.y + 1, p.z - 1}, {p.x + 1, p.y + 1, p.z - 1},
        {p.x - 1, p.y - 1, p.z + 1}, {p.x + 1, p.y - 1, p.z + 1},
        {p.x - 1, p.y + 1, p.z + 1}, {p.x + 1, p.y + 1, p.z + 1}
    };

    double densities_q[8];
    for (int i = 0; i < 8; ++i) {
        int q_idx = ((q[i].x >= 0 && q[i].x < nx - 1) ? 1 : 0) |
                    ((q[i].y >= 0 && q[i].y < ny - 1) ? 2 : 0) |
                    ((q[i].z >= 0 && q[i].z < nz - 1) ? 4 : 0);
        densities_q[i] = densities[q_idx]; // OOB read here
    }

    // Marching Cubes logic here
    // ...
}
