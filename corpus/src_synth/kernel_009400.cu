// task: Compute pairwise identity for a matrix of gene sequences using BLOSUM62.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   input_matrix: pointer to input matrix on device, size: number of elements in the matrix, blosum62_table: pointer to BLOSUM62 table on device
// bounds: input_matrix is a square matrix with side length sqrt(size), blosum62_table is a 62x62 float matrix
// launch: grid size should be (sqrt(size)/blockDim.x + 1, sqrt(size)/blockDim.y + 1), block size should divide sqrt(size)
extern "C" __global__ void kernel_entry(float* input_matrix, int size, const float* blosum62_table) {
    __shared__ float shared_blosum62[62][62];
    int row = blockIdx.x * blockDim.y + threadIdx.y;
    int col = blockIdx.y * blockDim.x + threadIdx.x;

    if (row < size && col < size) {
        // Initialize shared BLOSUM62 table
        for (int i = 0; i < 62; ++i) {
            for (int j = 0; j < 62; ++j) {
                shared_blosum62[i][j] = blosum62_table[i * 62 + j];
            }
        }

        // Compute pairwise identity
        int base_row = row * size;
        for (int i = col; i < size; ++i) {
            float max_score = -10.0f;
            char a = input_matrix[base_row + i];
            for (int j = 0; j < 62; ++j) {
                if (a == 'A' + j) {
                    max_score = shared_blosum62[j][j];
                    break;
                }
            }
            float score = max_score;
            for (int j = col; j < size; ++j) {
                char b = input_matrix[base_row + i] + (j - col);
                int idx_a = a - 'A';
                int idx_b = b - 'A';
                if (idx_a >= 0 && idx_a < 62 && idx_b >= 0 && idx_b < 62) {
                    score += shared_blosum62[idx_a][idx_b];
                }
            }
            input_matrix[base_row + i] = score;
        }
    }
}
