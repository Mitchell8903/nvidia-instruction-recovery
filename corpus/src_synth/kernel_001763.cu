// task: Apply a fixed rotation matrix to a 3D vector batch for float32
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   input_vectors: Pointer to input 3D vectors (float32)
//         output_vectors: Pointer to output 3D vectors (float32)
//         rotation_matrix: Pointer to 4x4 rotation matrix (float32)
//         num_vectors: Number of vectors to process
// bounds: num_vectors > 0, input_vectors and output_vectors are aligned on 16B boundaries
// launch: grid-stride loop with at least one block per vector

extern "C" __global__ void kernel_entry(float* input_vectors, float* output_vectors, const float* rotation_matrix, int num_vectors) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_vectors) {
        // Load the 3D vector
        float x = input_vectors[idx * 4];
        float y = input_vectors[idx * 4 + 1];
        float z = input_vectors[idx * 4 + 2];

        // Store the result before applying rotation matrix
        output_vectors[idx * 4] = x;
        output_vectors[idx * 4 + 1] = y;
        output_vectors[idx * 4 + 2] = z;

        // Apply rotation matrix
        float out_x = rotation_matrix[0] * x + rotation_matrix[1] * y + rotation_matrix[2] * z;
        float out_y = rotation_matrix[4] * x + rotation_matrix[5] * y + rotation_matrix[6] * z;
        float out_z = rotation_matrix[8] * x + rotation_matrix[9] * y + rotation_matrix[10] * z;

        // Overwrite the result
        output_vectors[idx * 4] = out_x;
        output_vectors[idx * 4 + 1] = out_y;
        output_vectors[idx * 4 + 2] = out_z;
    }
}
