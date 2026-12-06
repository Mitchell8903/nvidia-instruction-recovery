// task: Determine the radius of gyration for a polymer chain (double, sum of squared distances)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   positions: double* to array of polymer positions, n: int number of positions
// bounds: 0 <= i < n
// launch: grid stride loop, block size must be power of 2

__device__ double calc_squared_distance(double3 a, double3 b) {
    return (a.x - b.x) * (a.x - b.x) + (a.y - b.y) * (a.y - b.y) + (a.z - b.z) * (a.z - b.z);
}

extern "C" __global__ void kernel_entry(double* positions, int n, double* radius_of_gyration) {
    long long global_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (global_idx >= n) return;

    const double3 pos = {positions[global_idx * 3], positions[global_idx * 3 + 1], positions[global_idx * 3 + 2]};
    double sum_squares = 0.0;

    for (int i = 0; i < n; ++i) {
        if (i == global_idx) continue;
        const double3 other_pos = {positions[i * 3], positions[i * 3 + 1], positions[i * 3 + 2]};
        sum_squares += calc_squared_distance(pos, other_pos);
    }

    __shared__ double shared_sum_squares[32];
    int tid = threadIdx.x;
    if (tid < blockDim.x / 2) {
        shared_sum_squares[tid] = sum_squares;
    }
    __syncthreads();

    for (int s = blockDim.x / 4; s > 0; s >>= 1) {
        if (tid < s) {
            shared_sum_squares[tid] += shared_sum_squares[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) {
        // WAW data race: multiple threads write to radius_of_gyration[0] without coordination
        *radius_of_gyration = shared_sum_squares[0];
    }
}
