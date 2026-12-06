// task: Initialize pBest positions (float) and fitness (float) by comparing against a reference pBest.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   ref_pBest (const float*), new_pBest (float*), fitness (float*), count (int)
// bounds: ref_pBest and new_pBest must be valid for at least count elements each
// launch: grid-stride loop with 1D block, 1D grid

extern "C" __global__ void kernel_entry(const float* ref_pBest, float* new_pBest, float* fitness, int count) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= count) return;

    float ref_value = ref_pBest[idx];
    // Removed __syncthreads() here to create a RAW race
    float new_value = new_pBest[idx];

    if (new_value < ref_value) {
        new_pBest[idx] = ref_value; // Race condition
        fitness[idx] = 1.0f - (new_value / ref_value);
    } else {
        fitness[idx] = 0.0f;
    }
}
