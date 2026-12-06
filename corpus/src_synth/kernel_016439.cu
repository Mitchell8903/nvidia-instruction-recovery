// task: Decay a resource field on a 3D grid with a power-law decay (double)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   data - 4D array of resource values, double
//         decay_rate - decay rate factor, double
// bounds: data is a 3D array with dimensions [x][y][z]
// launch: [grid_dim] = [block_size * grid_size_x], block_size_y = 1, block_size_z = 1

__device__ void decay(double &value, const double decay_rate) {
    value *= pow(decay_rate, -0.5);
}

extern "C" __global__ void kernel_entry(double *data, int size_x, int size_y, int size_z, const double decay_rate) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;
    long long z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x >= size_x || y >= size_y || z >= size_z) return;

    double *value_ptr = data + x + y * size_x + z * size_x * size_y;
    if (threadIdx.x < 16) { __syncthreads(); } // Divergent barrier
    decay(*value_ptr, decay_rate);
}
