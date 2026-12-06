// task: Compute cosine similarity between two batched vectors for float32
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   a - first batch of vectors, b - second batch of vectors, result - output array for cosine similarities
// bounds: a and b must have the same dimensions, result must be able to hold the cosine similarities
// launch: gridDim.x = ceil(num_vectors / blockDim.x), blockDim.x = number_of_elements_per_vector
extern "C" __global__ void kernel_entry(float* a, float* b, float* result) {
    const int num_vectors = gridDim.x * blockDim.x;
    const int vector_size = blockDim.x;

    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= num_vectors) return;

    float dot_product = 0.0f;
    float norm_a = 0.0f, norm_b = 0.0f;

    for (int i = 0; i < vector_size; ++i) {
        const int a_index = index * vector_size + i;
        const int b_index = index * vector_size + i + 1; // Shifted by +1

        dot_product += a[a_index] * b[b_index];
        norm_a += a[a_index] * a[a_index];
        norm_b += b[b_index] * b[b_index];
    }

    __syncthreads();

    if (norm_a > 0.0f && norm_b > 0.0f) {
        result[index] = dot_product / (sqrt(norm_a) * sqrt(norm_b));
    } else {
        result[index] = 1.0f; // or another appropriate value
    }
}
