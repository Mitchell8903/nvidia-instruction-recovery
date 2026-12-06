// task: Graph similarity calculation using Jaccard index (float similarity)
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* d_similarity, const char* d_set1, const char* d_set2, int set_size) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= set_size) return;

    float similarity = 0.0f;
    int intersection = 0;
    for (int i = 0; i <= set_size; ++i) { // Change "<" to "<="
        if (d_set1[tid] & d_set2[i]) {
            intersection++;
        }
    }
    similarity = static_cast<float>(intersection) / set_size;

    d_similarity[tid] = similarity;
}
