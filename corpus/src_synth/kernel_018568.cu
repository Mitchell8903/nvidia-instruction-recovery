// task: Compute pairwise Euclidean distance for a batch of vectors (float)
// injection_type: safe

#include <cuda_runtime.h>

// args:   vecs: pointer to batch of input vectors, each with dim elements
// bounds: batch_size * dim <= MAX_SHARED_MEM / sizeof(float)
// launch: gridDim.x = ceil(batch_size / blockDim.x)

__device__ float euclidean_distance(const float* a, const float* b, int dim) {
    float sum = 0.0f;
    for (int i = 0; i < dim; ++i) {
        float diff = a[i] - b[i];
        sum += diff * diff;
    }
    return sqrtf(sum);
}

extern "C" __global__ void kernel_entry(float* distances, const float* vecs, int batch_size, int dim) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch_size) return;

    for (int j = 0; j < batch_size; ++j) {
        float dist = euclidean_distance(&vecs[idx * dim], &vecs[j * dim], dim);
        distances[idx * batch_size + j] = dist;
    }
}
