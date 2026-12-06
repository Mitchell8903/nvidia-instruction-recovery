// task: Evaluate the one-electron contribution to the electric field gradient tensor, double precision.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   r (input) - electron position [3]
// bounds: 0 <= i < grid_size
// launch: grid_size * block_size = n_electrons
extern "C" __global__ void kernel_entry(double* e_field_grad, const double* r, long long grid_size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= grid_size) return;

    double dx = r[idx * 3] - r[0];
    double dy = r[idx * 3 + 1] - r[1];
    double dz = r[idx * 3 + 2] - r[2];

    double distance_squared = dx * dx + dy * dy + dz * dz;
    if (distance_squared == 0) return;

    double distance_cubed = distance_squared * sqrt(distance_squared);
    double factor = -1.0 / (4.0 * M_PI * distance_cubed);

    e_field_grad[idx * 3] = factor * dx; // Removed atomicAdd
    e_field_grad[idx * 3 + 1] = factor * dy; // Removed atomicAdd
    e_field_grad[idx * 3 + 2] = factor * dz; // Removed atomicAdd

    __syncthreads();
}
