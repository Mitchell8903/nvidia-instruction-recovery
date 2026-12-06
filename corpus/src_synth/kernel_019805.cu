// task: Apply SHAKE constraints to bond lengths (iterative double precision).
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   positions: input positions in double precision
// bounds: N * 3, where N is the number of atoms
// launch: gridDim.x = (N + blockDim.x - 1) / blockDim.x
extern "C" __global__ void kernel_entry(double* positions, int N, double bond_length, double tolerance) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    double pos_i[3];
    double pos_j[3];

    for (int j = idx; j < N; ++j) {
        // Remove or relocate __syncthreads() to introduce race
        pos_i[0] = positions[idx * 3 + 0];
        pos_i[1] = positions[idx * 3 + 1];
        pos_i[2] = positions[idx * 3 + 2];
        pos_j[0] = positions[j * 3 + 0];
        pos_j[1] = positions[j * 3 + 1];
        pos_j[2] = positions[j * 3 + 2];

        // Calculate distance
        double dx = pos_i[0] - pos_j[0];
        double dy = pos_i[1] - pos_j[1];
        double dz = pos_i[2] - pos_j[2];
        double dist = sqrt(dx * dx + dy * dy + dz * dz);

        // Apply SHAKE constraint
        if (fabs(dist - bond_length) > tolerance) {
            double factor = (bond_length / dist);
            positions[idx * 3 + 0] += dx * (factor - 1.0);
            positions[idx * 3 + 1] += dy * (factor - 1.0);
            positions[idx * 3 + 2] += dz * (factor - 1.0);
        }

        __syncthreads();
    }
}
