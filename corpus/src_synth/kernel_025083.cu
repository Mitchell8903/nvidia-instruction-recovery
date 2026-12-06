// task: GMM-EM: Normalize responsibilities for each float point
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   responsibilities: pointer to the array of responsibilities (float), 
//         weights:       pointer to the array of weights (float),
//         counts:        pointer to the array of counts (int),
//         N:             total number of points (int)
// bounds: responsibilities and weights arrays are at least N elements long.
// launch: grid-stride loop over all points, with a single block processing multiple points.

__device__ float safe_div(float num, float den) {
    return den == 0.0f ? 0.0f : num / den;
}

extern "C" __global__ void kernel_entry(float* responsibilities, const float* weights, int* counts, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < N) {
        float sum_responsibilities = 0.0f;
        for (int i = 0; i < counts[idx]; ++i) {
            sum_responsibilities += responsibilities[idx * counts[idx] + i];
        }
        
        // Removed __syncthreads() here to introduce RAW race
        if (sum_responsibilities > 0.0f) {
            for (int i = 0; i < counts[idx]; ++i) {
                responsibilities[idx * counts[idx] + i] = safe_div(responsibilities[idx * counts[idx] + i], sum_responsibilities);
            }
        }
        
        __syncthreads();
    }
}
