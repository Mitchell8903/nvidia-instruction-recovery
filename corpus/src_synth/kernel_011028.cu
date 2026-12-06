// task: Simulate portfolio rebalancing with transaction costs (double, optimization per path)
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(double* portfolio, double* weights, int num_assets, int num_paths, double transaction_cost) {
    int asset = blockIdx.x * blockDim.x + threadIdx.x;
    if (asset >= num_assets) return;

    for (int path = 0; path < num_paths; ++path) {
        long long index = path * num_assets + asset;
        if (index < 0 || index >= num_assets * num_paths) continue;

        double current_weight = weights[index]; // Read
        __syncthreads(); // Missing barrier
        double new_weight = current_weight - transaction_cost / num_assets; // Write
        if (new_weight < 0) new_weight = 0;

        weights[index] = new_weight;
    }
}
