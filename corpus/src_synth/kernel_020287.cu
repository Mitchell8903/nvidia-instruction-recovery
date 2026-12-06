// task: Compute work done by external forces on a system (double, F.dr sum)
// injection_type: safe

#include <cuda_runtime.h>

// args:   force: double pointer to external forces, dr: double pointer to displacement increments, N: int number of particles
// bounds: assume 0 <= i < N for valid indices
// launch: can be launched with any grid and block size

__device__ double distance(double x1, double y1, double z1, double x2, double y2, double z2) {
    double dx = x2 - x1;
    double dy = y2 - y1;
    double dz = z2 - z1;
    return dx * dx + dy * dy + dz * dz;
}

__device__ void update_work(double* work, double forceX, double forceY, double forceZ, double drX, double drY, double drZ) {
    atomicAdd(work, forceX * drX + forceY * drY + forceZ * drZ);
}

extern "C" __global__ void kernel_entry(const double* force, const double* dr, double* work, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < N) {
        double forceX = force[idx];
        double forceY = force[N + idx];
        double forceZ = force[2 * N + idx];
        
        double drX = dr[idx];
        double drY = dr[N + idx];
        double drZ = dr[2 * N + idx];
        
        update_work(work, forceX, forceY, forceZ, drX, drY, drZ);
    }
}
