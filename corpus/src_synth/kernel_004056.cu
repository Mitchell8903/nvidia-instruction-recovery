// task: PageRank damping factor application for float scores
// injection_type: safe

#include <cuda_runtime.h>

// args:   scores: input float array of scores, n: number of elements in scores
// bounds: 0 <= i < n for all accesses to scores[i]
// launch: grid-stride loop; each thread processes one element

extern "C" __global__ void kernel_entry(float* scores, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= n) return;

    float damping_factor = 0.85f;
    float new_score = damping_factor * scores[idx] + (1.0f - damping_factor) / n;
    scores[idx] = new_score;
}
