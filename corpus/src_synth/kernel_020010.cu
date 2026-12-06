// task: Compute PME self-energy correction (double precision).
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const double* positions,  // [n_particles * 3] Particle positions in 3D space.
    const double* charges,    // [n_particles] Particle charges.
    double* correction,     // [1] Resulting PME self-energy correction.
    int n_particles)          // Number of particles.
{
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_particles) {
        return;
    }

    double pos_x = positions[idx * 3];  // OOB READ: should be `positions[idx * 3]`
    double pos_y = positions[idx * 3 + 1];
    double pos_z = positions[idx * 3 + 2];
    double charge = charges[idx];

    double sum = 0.0;
    for (int j = 0; j < n_particles; ++j) {
        if (j == idx) continue;

        long long jdx = j * 3;
        double dx = pos_x - positions[jdx];
        double dy = pos_y - positions[jdx + 1];
        double dz = pos_z - positions[jdx + 2];

        double r = sqrt(dx * dx + dy * dy + dz * dz);
        if (r > 0.0) {
            sum += charge * charges[j] / r;
        }
    }

    __shared__ double shared_sum[256];
    int tid = threadIdx.x;
    shared_sum[tid] = sum;
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            shared_sum[tid] += shared_sum[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) {
        correction[0] += shared_sum[0];
    }
}
