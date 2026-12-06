// task: Compute cosine similarity between two batched vectors for half precision
// injection_type: waw_data_race

#include <cuda_runtime.h>
#define PI 3.14159265358979323846f

__device__ float cos_sim(float* a, float* b, int size) {
    float dot_product = 0.0f;
    float norm_a = 0.0f, norm_b = 0.0f;

    for (int i = 0; i < size; ++i) {
        dot_product += a[i] * b[i];
        norm_a += a[i] * a[i];
        norm_b += b[i] * b[i];
    }

    return dot_product / (sqrt(norm_a) * sqrt(norm_b));
}

extern "C" __global__ void kernel_entry(float* a, float* b, float* output, int batch_size, int vector_size) {
    int batch_index = blockIdx.x * blockDim.x + threadIdx.x;
    if (batch_index < batch_size) {
        // Remove the check that serializes writes from multiple threads to one slot
        output[batch_index] = cos_sim(a + batch_index * vector_size, b + batch_index * vector_size, vector_size);
    }
}
