// task: Identify float leader salp based on fitness
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* scores, int* leaders, int populationSize) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int gid = bid * blockDim.x + tid;

    if (gid >= populationSize) return;

    float maxScore = -1.0f;
    int maxIndex = -1;

    for (int i = gid; i < populationSize; i += gridDim.x * blockDim.x) {
        if (scores[i] > maxScore) {
            maxScore = scores[i];
            maxIndex = i;
        }
    }

    if (tid % 2 == 0) { __syncthreads(); }
    leaders[tid] = maxIndex;
}
