// task: JFA to calculate minimum squared distance to any site (float).
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float *data, int n, int m) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n * m) return;

    float min_distance_squared = __FLT_MAX__;
    for (int i = 0; i < n * m; ++i) {
        float distance_squared = (data[idx] - data[i]) * (data[idx] - data[i]);
        if (distance_squared < min_distance_squared) {
            min_distance_squared = distance_squared;
        }
    }

    __shared__ float shared_min[256];
    shared_min[threadIdx.x] = min_distance_squared;

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            shared_min[threadIdx.x] = fminf(shared_min[threadIdx.x], shared_min[threadIdx.x + s]);
        }
        __syncthreads();
    }

    // Removed the __syncthreads() here
    if (threadIdx.x == 0) {
        data[idx] = shared_min[0];
    }
}
