// task: Calculate capital requirement (float, simple sum of risk measures)
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* risk_measures, float* capital_requirement, int n_risk_measures) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= n_risk_measures) {
        return;
    }
    
    // Removed __syncthreads() to introduce WAR data race
    atomicAdd(capital_requirement, risk_measures[idx]);
}
