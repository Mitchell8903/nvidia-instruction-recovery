// task: Update anomaly score thresholds based on posterior samples (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* __restrict__ scores,
                                       float* __restrict__ posteriors,
                                       float* __restrict__ thresholds,
                                       const int* __restrict__ indices,
                                       const int N) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        const int i = indices[idx];
        const float score = scores[i];
        const float posterior = posteriors[i];

        if (posterior > thresholds[i]) {
            // Removed __syncthreads()
            thresholds[i] = min(thresholds[i], score);
        }
    }
}
