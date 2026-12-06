// task: MC pricing for Asian options, calculating both arithmetic and geometric averages (float).
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* prices, float* result_arith, float* result_geom, int num_paths, int num_steps) {
    long long tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= num_paths) return;

    float sum_arith = 0.0f;
    float product_geom = 1.0f;

    for (int step = 0; step < num_steps; ++step) {
        float price = prices[tid * num_steps + step];
        sum_arith += price;
        product_geom *= price;
        __syncthreads(); // Added synchronization barrier
    }

    result_arith[tid] = sum_arith / num_steps;
    result_geom[tid] = powf(product_geom, 1.0f / num_steps);
}
