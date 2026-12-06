// task: Assess supplier risk score (float, combine financial, geopolitical, performance metrics).
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   float* scores - output array for risk scores
// bounds: scores is a pointer to an array of size nSuppliers
// launch: 1 block per supplier, at least one thread per supplier

__device__ float calculateRisk(float financial, float geopolitical, float performance) {
    return (financial * 0.4f) + (geopolitical * 0.35f) + (performance * 0.25f);
}

extern "C" __global__ void kernel_entry(float* scores, const float* financials, const float* geopolitics, const float* performances, int nSuppliers) {
    long long idx = blockIdx.x;

    if (idx >= nSuppliers) return;

    float financial = financials[idx];
    float geopolitical = geopolitics[idx];

    // Removed the __syncthreads() here
    scores[idx] = calculateRisk(financial, geopolitical, performances[idx]);  // Performance read moved before write

}
