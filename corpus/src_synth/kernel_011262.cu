// task: Compute L1 distance between float vector and database vectors (for Manhattan distance).
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(const float* vector, const float* database, float* output, int vector_dim, int db_size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= db_size) return;

    float distance = 0.0f;
    for (int i = 0; i <= vector_dim; ++i) { // Out-of-bounds write: change '<' to '<='
        distance += fabs(vector[i] - database[idx * vector_dim + i]);
    }
    output[idx] = distance;
}
