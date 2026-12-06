// task: Deposit particle charges to a non-uniform grid (float, linear interpolation).
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* __restrict__ grid, const float* __restrict__ particles,
                                       const int* __restrict__ particle_indices, const float* __restrict__ weights,
                                       const float* __restrict__ coords, const float* __restrict__ scales,
                                       const long long num_particles, const long long grid_size) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_particles) return;

    const int particle_index = particle_indices[idx];
    const float weight = weights[idx];
    const float x = coords[3 * idx] / scales[particle_index];
    const float y = coords[3 * idx + 1] / scales[particle_index];
    const float z = coords[3 * idx + 2] / scales[particle_index];

    const long long xi = static_cast<long long>(x);
    const long long yi = static_cast<long long>(y);
    const long long zi = static_cast<long long>(z);

    const float wx = x - xi;
    const float wy = y - yi;
    const float wz = z - zi;

    const long long i0 = xi * grid_size + yi * grid_size + zi;
    const long long i1 = xi * grid_size + yi * grid_size + (zi + 1);
    const long long i2 = xi * grid_size + (yi + 1) * grid_size + zi;
    const long long i3 = xi * grid_size + (yi + 1) * grid_size + (zi + 1);
    const long long i4 = (xi + 1) * grid_size + yi * grid_size + zi;
    const long long i5 = (xi + 1) * grid_size + yi * grid_size + (zi + 1);
    const long long i6 = (xi + 1) * grid_size + (yi + 1) * grid_size + zi;
    const long long i7 = (xi + 1) * grid_size + (yi + 1) * grid_size + (zi + 1);

    // Inject oob_read vulnerability
    atomicAdd(&grid[i0], weight * (1 - wx) * (1 - wy) * (1 - wz));
    atomicAdd(&grid[i1], weight * (wx) * (1 - wy) * (1 - wz));
    atomicAdd(&grid[i2], weight * (1 - wx) * (wy) * (1 - wz));
    atomicAdd(&grid[i3], weight * (wx) * (wy) * (1 - wz));
    atomicAdd(&grid[i4], weight * (1 - wx) * (1 - wy) * (wz));
    atomicAdd(&grid[i5], weight * (wx) * (1 - wy) * (wz));
    atomicAdd(&grid[i6], weight * (1 - wx) * (wy) * (wz));
    atomicAdd(&grid[i7], weight * (wx) * (wy) * (wz));
}
