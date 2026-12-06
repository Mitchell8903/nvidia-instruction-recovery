// task: Compute RMSD of particle positions against a reference configuration (double)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   pos: double* - Array of particle positions in 3D space.
// bounds: pos is a pointer to an array of doubles with at least 3*n elements, where n is the number of particles.
// launch: The grid and block size should be chosen such that each thread processes one particle.

__device__ inline double squared_diff(double a, double b) {
    return (a - b) * (a - b);
}

extern "C" __global__ void kernel_entry(const double* pos, const double* ref_pos, double* rmsd_out, int n_particles) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (index < n_particles) {
        double diff_x = squared_diff(pos[index * 3], ref_pos[index * 3]);
        double diff_y = squared_diff(pos[index * 3 + 1], ref_pos[index * 3 + 1]);
        double diff_z = squared_diff(pos[index * 3 + 2], ref_pos[index * 3 + 2]);

        __shared__ double shared_rmsd;
        if (threadIdx.x == 0) {
            shared_rmsd = diff_x + diff_y + diff_z;
        }

        for (int stride = blockDim.x / 2; stride > 0; stride /= 2) {
            if (threadIdx.x < stride) {
                shared_rmsd += __shfl_down_sync(0xFFFFFFFF, shared_rmsd, stride);
            }
        }

        __syncthreads();

        if (threadIdx.x == 0) {
            rmsd_out[blockIdx.x] = sqrtf(shared_rmsd / n_particles);
        }
    }
}
