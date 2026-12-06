// task: Filter PSMs by a user-defined score range (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* scores, float min_score, float max_score, int num_psms) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(num_psms)) return;

    float score = scores[idx];
    if (score < min_score || score > max_score) {
        scores[idx] = -1.0f; // Mark as filtered
    }
}
