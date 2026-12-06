// task: Affinity Prop: Compute pairwise similarities for a batch of float points in shared memory
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   points - input batch of float points, N points, each point has D dimensions
// bounds: points is at least 1x1, N and D are positive integers
// launch: grid-stride loop over N, block size depends on D

__device__ float compute_similarity(float* a, float* b, int D) {
    float sum = 0.0f;
    for (int i = 0; i < D; ++i) {
        float diff = a[i] - b[i];
        sum += diff * diff;
    }
    return -sum; // Convert to negative similarity
}

extern "C" __global__ void kernel_entry(float* points, float* similarities, int N, int D) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    float* point = points + idx * D;
    for (int j = 0; j < N; ++j) {
        if (j == idx) continue; // Avoid self-comparison
        similarities[idx * N + j] = compute_similarity(point, points + j * D, D); // Removed atomic operation and serialisation guard
    }
}
