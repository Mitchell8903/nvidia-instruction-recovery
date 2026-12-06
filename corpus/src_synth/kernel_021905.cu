// task: Apply a specific transformation matrix to float gene vectors.
// injection_type: safe

#include <cuda_runtime.h>

// args:   input_ptr - pointer to input gene vectors (float)
//         output_ptr - pointer to output transformed vectors (float)
//         transform_matrix_ptr - pointer to transformation matrix (3x3 float)
//         num_vectors - number of gene vectors to transform
// bounds: input_ptr, output_ptr, transform_matrix_ptr are valid pointers
// launch: grid size = ceil(num_vectors / blockDim.x), block size = blockDim.x

extern "C" __global__ void kernel_entry(float* input_ptr, float* output_ptr, const float* transform_matrix_ptr, int num_vectors) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_vectors) return;

    const float* matrix_row = transform_matrix_ptr;
    for (int i = 0; i < 3; ++i) {
        output_ptr[idx * 3 + i] = 0.0f;
        for (int j = 0; j < 3; ++j) {
            output_ptr[idx * 3 + i] += input_ptr[idx * 3 + j] * matrix_row[j];
        }
    }
}
