// task: Perform a localized weighted average (double) for pricing, using shared memory for neighbor data.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   input_data    [double*] - Input data array
//         weights       [double*] - Weights array
//         output        [double*] - Output array
//         grid_size     [int]     - Grid size (number of elements)
//         neighbor_radius [int]   - Radius of neighbors to consider
// bounds: input_data and weights have at least grid_size * sizeof(double) bytes allocated
// launch: Each thread calculates the localized weighted average for its corresponding element in input_data

__device__ double calculate_weighted_average(const double* data, const double* weights, int index, int neighbor_radius, int size) {
    __shared__ double shared_data[128];
    __shared__ double shared_weights[128];

    int tid = threadIdx.x;
    int gid = blockIdx.x * blockDim.x + threadIdx.x;

    if (gid < size) {
        shared_data[tid] = data[gid];
        shared_weights[tid] = weights[gid];
    } else {
        shared_data[tid] = 0.0;
        shared_weights[tid] = 0.0;
    }

    __syncthreads();

    double sum = 0.0;
    for (int i = -neighbor_radius; i <= neighbor_radius; ++i) {
        int idx = tid + i;
        if (idx >= 0 && idx < blockDim.x) {
            sum += shared_data[idx] * shared_weights[idx];
        }
    }

    return sum;
}

extern "C" __global__ void kernel_entry(double* input_data, double* weights, double* output, int grid_size, int neighbor_radius) {
    int gid = blockIdx.x * blockDim.x + threadIdx.x;

    if (gid < grid_size) {
        double weighted_avg = calculate_weighted_average(input_data, weights, gid, neighbor_radius, grid_size);
        output[gid] = weighted_avg;
    }
}
