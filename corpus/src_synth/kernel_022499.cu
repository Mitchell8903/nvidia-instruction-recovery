// task: Calculate distance matrix using squared Euclidean distance (float).
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ float compute_distance(float* vec1, float* vec2, int dim) {
    float dist = 0.0f;
    for (int i = 0; i < dim; ++i) {
        float diff = vec1[i] - vec2[i];
        dist += diff * diff;
    }
    return dist;
}

extern "C" __global__ void kernel_entry(float* data, float* result, int num_vectors, int vector_dim) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_vectors * num_vectors) {
        int row = idx / num_vectors;
        int col = idx % num_vectors;
        if (row == col) {
            result[idx] = 0.0f; // Distance to self is zero
        } else {
            float* vec1 = data + row * vector_dim;
            float* vec2 = data + col * vector_dim;
            result[idx] = compute_distance(vec1, vec2, vector_dim);
        }
    }
}
