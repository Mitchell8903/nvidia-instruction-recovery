// task: Accumulate total distance traveled by vehicles (double)
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(double* distances, int num_vehicles) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(num_vehicles)) return;

    double total_distance = 0.0;
    for (; idx < static_cast<long long>(num_vehicles); idx += gridDim.x * blockDim.x) {
        total_distance += distances[idx];
    }

    extern __shared__ double shared_dist[];
    shared_dist[threadIdx.x] = total_distance;
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            shared_dist[threadIdx.x] += shared_dist[threadIdx.x + s];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        distances[blockIdx.x] = shared_dist[0];
    }
}
