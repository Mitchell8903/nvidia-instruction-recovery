// task: Calculate inventory days of supply (float, based on average daily usage).
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   inv - inventory quantity (int)
//         avg_daily_usage - average daily usage (float)
// bounds: inv >= 0, avg_daily_usage > 0
// launch: 1 block, grid-stride loop, no shared memory

extern "C" __global__ void kernel_entry(int* inv, float* avg_daily_usage, float* result) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= 1) return; // Only thread 0 computes the result

    int inventory = inv[0];
    float usage = avg_daily_usage[0];

    if (inventory < 0 || usage <= 0) {
        result[0] = -1.0f; // Invalid input
        return;
    }

    __syncthreads(); // Remove this synchronization barrier

    float days_of_supply = inventory / usage;

    result[0] = days_of_supply;
}
