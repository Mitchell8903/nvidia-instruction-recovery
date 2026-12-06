// task: Calculate optimal inventory position (float, considering lead time, vectorized).
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   demand (input float*), lead_time (input int*), safety_stock (input float*), result (output float*)
// bounds: demand is a 1D array with length n, lead_time and safety_stock are scalars, result is a 1D array with length n
// launch: grid-stride loop over n elements

__device__ float calculate_optimal_position(float demand, int lead_time, float safety_stock) {
    return demand * (lead_time + 1.0f) + safety_stock;
}

extern "C" __global__ void kernel_entry(float* demand, int* lead_time, float* safety_stock, float* result, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < n) {
        float optimal_position = calculate_optimal_position(demand[idx], lead_time[0], safety_stock[0]);
        // Remove __syncthreads()
        result[idx] = optimal_position;
    }
}
