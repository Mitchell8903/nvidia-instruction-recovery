// task: Update `float` flow rate in a network edge based on `int` packet arrival/departure events using `atomic_add`.
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ void updateFlowRate(float* __restrict__ flowRate, int event, float rateChange) {
    if (event == 0) { // Arrival
        *flowRate = *flowRate + rateChange; // Plain write instead of atomicAdd
    } else { // Departure
        *flowRate = *flowRate - rateChange; // Plain write instead of atomicSub
    }
}

extern "C" __global__ void kernel_entry(float* __restrict__ flowRates, int* __restrict__ events, float* __restrict__ ratesChanges, int numEvents) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < numEvents) {
        updateFlowRate(&flowRates[idx], events[idx], ratesChanges[idx]);
    }
}
