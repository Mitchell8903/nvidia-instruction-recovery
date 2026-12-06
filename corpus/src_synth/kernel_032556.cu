// task: Docking score reduction (float, warp-level min)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   float* scores - input scores array; int num_scores - number of scores to process
// bounds: num_scores > 0
// launch: any grid/block size

extern "C" __global__ void kernel_entry(float* scores, int num_scores) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(num_scores)) return;

    float min_score = scores[idx];
    for (int offset = warpSize / 2; offset > 0; offset /= 2) {
        __syncthreads();
        if (offset <= idx && idx < num_scores) {
            min_score = fminf(min_score, scores[idx + offset]);
        }
    }
    // Remove the if condition to introduce a WAW race
    scores[idx] = min_score;  // Vulnerable write
}
