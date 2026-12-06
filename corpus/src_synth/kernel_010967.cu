// task: Evaluate cash flow at risk (CFaR) (float, sum of cash flows, VaR percentile)
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ float calculateVaR(float *cashFlows, int numCashFlows, float varPercentile) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= numCashFlows) return 0.0f;

    float cashFlow = cashFlows[index];
    float varValue = cashFlow * varPercentile;

    return varValue;
}

extern "C" __global__ void kernel_entry(float *cashFlows, int numCashFlows, float varPercentile, float *output) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= numCashFlows) return;

    output[index] = calculateVaR(cashFlows, numCashFlows, varPercentile);
}
