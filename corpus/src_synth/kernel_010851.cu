// task: Calculate MVA for a portfolio of trades (float, sum over counterparties, Monte Carlo)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   float *trades - pointer to array of trade values
//         int *counterparties - pointer to array of counterparties for each trade
//         float *mva - output array to store MVA for each counterparty
// bounds: 0 <= i < num_trades, 0 <= counterparties[i] < num_counterparties
// launch: (num_trades + blockDim.x - 1) / blockDim.x threads

__device__ __forceinline__ float safe_access(float *array, int index, int size) {
    return index >= 0 && index < size ? array[index] : 0.0f;
}

extern "C" __global__ void kernel_entry(const float *trades, const int *counterparties, float *mva, int num_trades, int num_counterparties) {
    int trade_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (trade_idx >= num_trades) return;

    int counterparty = counterparties[trade_idx];
    mva[counterparty] += trades[trade_idx];  // Removed atomicAdd
}
