// task: Update position (double) by adding velocity and then re-normalizing.
// injection_type: safe

#include <cuda_runtime.h>

// args:   pos:     double* - pointer to the position array
//         vel:     double* - pointer to the velocity array
//         invnorm: double  - inverse of the norm (1 / sqrt(x^2 + y^2 + z^2))
// bounds: pos and vel have the same length
// launch: none
extern "C" __global__ void kernel_entry(double* pos, const double* vel, double invnorm) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < 3) {
        __shared__ double shared_pos[3];
        __shared__ double shared_vel[3];

        // Load data into shared memory
        shared_pos[threadIdx.x] = pos[idx];
        shared_vel[threadIdx.x] = vel[idx];
        __syncthreads();

        // Update position
        shared_pos[threadIdx.x] += shared_vel[threadIdx.x];

        // Normalize
        double norm_squared = shared_pos[0] * shared_pos[0] + shared_pos[1] * shared_pos[1] + shared_pos[2] * shared_pos[2];
        if (norm_squared != 0.0) {
            shared_pos[threadIdx.x] *= invnorm;
        }

        // Write back to global memory
        pos[idx] = shared_pos[threadIdx.x];
    }
}
