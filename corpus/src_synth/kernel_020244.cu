// task: Calculate dipole moment of a molecule (double, sum of q*r)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   charge[0:N]: charges of atoms, position[0:3*N]: positions of atoms, N: number of atoms
// bounds: N > 0, positions are in 3D space (charge and position arrays have valid values)
// launch: gridDim.x * blockDim.x >= N

__device__ double calc_distance(float* pos1, float* pos2) {
    float dx = pos1[0] - pos2[0];
    float dy = pos1[1] - pos2[1];
    float dz = pos1[2] - pos2[2];
    return sqrtf(dx * dx + dy * dy + dz * dz);
}

extern "C" __global__ void kernel_entry(double* dipole_moment, const float* charge, const float* position, int N) {
    double moment_x = 0.0;
    double moment_y = 0.0;
    double moment_z = 0.0;

    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < N) {
        for (long long i = 0; i <= N; ++i) { // Out-of-bounds write here
            float* pos1 = const_cast<float*>(&position[3 * i]);
            float* pos2 = const_cast<float*>(&position[3 * idx]);

            double distance = calc_distance(pos1, pos2);
            if (distance > 0.0) {
                moment_x += charge[i] * (pos1[0] - pos2[0]) / distance;
                moment_y += charge[i] * (pos1[1] - pos2[1]) / distance;
                moment_z += charge[i] * (pos1[2] - pos2[2]) / distance;
            }
        }
    }

    __syncthreads();

    // Reduction to compute total dipole moment
    if (threadIdx.x == 0) {
        double temp_x = 0.0, temp_y = 0.0, temp_z = 0.0;
        for (int i = 0; i < blockDim.x; ++i) {
            long long global_idx = blockIdx.x * blockDim.x + i;
            if (global_idx < N) {
                temp_x += moment_x;
                temp_y += moment_y;
                temp_z += moment_z;
            }
        }
        dipole_moment[blockIdx.x] = sqrtf(temp_x * temp_x + temp_y * temp_y + temp_z * temp_z);
    }
}
