// task: Calculate portfolio value per path (float, dot product of assets and weights)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   portfolio_value [output float], assets [input const float*], weights [input const float*], num_assets [int]
// bounds: num_assets > 0, grid_size * block_size >= num_paths
// launch: grid_size * block_size >= num_paths

__device__ float dot_product(const float* assets, const float* weights, int num_assets) {
    float sum = 0.0f;
    for (int i = threadIdx.x; i < num_assets; i += blockDim.x) {
        sum += assets[i] * weights[i];
    }
    __syncthreads();
    return sum;
}

extern "C" __global__ void kernel_entry(float* portfolio_value, const float* assets, const float* weights, int num_assets, int num_paths) {
    long long path_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (path_id >= num_paths) return;

    // Remove the if (threadIdx.x == 0) guard
    portfolio_value[path_id] = dot_product(&assets[path_id * num_assets], &weights[0], num_assets);
}
