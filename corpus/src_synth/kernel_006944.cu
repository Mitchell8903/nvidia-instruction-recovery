// task: Calculate non-bonded forces for specific particle types only (double)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   p1: positions of particles 1 (double)
//         p2: positions of particles 2 (double)
//         f1: forces on particles 1 (double)
//         f2: forces on particles 2 (double)
//         type1: types of particles 1 (int)
//         type2: types of particles 2 (int)
//         n1: number of particles in set 1
//         n2: number of particles in set 2
// bounds: p1, p2, f1, f2 are allocated with at least n1 and n2 elements respectively
// launch: gridDim.x * blockDim.x >= n1 + n2

extern "C" __global__ void kernel_entry(double* p1, double* p2, double* f1, double* f2, int* type1, int* type2, int n1, int n2) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n1) {
        // Apply force to particle 1
        for (int j = 0; j < n2; ++j) {
            double dx = p2[j*3] - p1[idx*3];
            double dy = p2[j*3+1] - p1[idx*3+1];
            double dz = p2[j*3+2] - p1[idx*3+2];
            double r = sqrt(dx*dx + dy*dy + dz*dz);
            if (r > 0) {
                double f = 1.0 / r; // Simple force calculation
                f1[idx*3] += dx * f;
                f1[idx*3+1] += dy * f;
                f1[idx*3+2] += dz * f;
            }
        }
    } else if (idx - n1 < n2) {
        // Apply force to particle 2
        for (int j = 0; j < n1; ++j) {
            double dx = p1[j*3] - p2[idx-n1*3];
            double dy = p1[j*3+1] - p2[idx-n1*3+1];
            double dz = p1[j*3+2] - p2[idx-n1*3+2];
            double r = sqrt(dx*dx + dy*dy + dz*dz);
            if (r > 0) {
                double f = 1.0 / r; // Simple force calculation
                f2[idx-n1*3] += dx * f;
                f2[idx-n1*3+1] += dy * f;
                f2[idx-n1*3+2] += dz * f;
            }
        }
    }
}
