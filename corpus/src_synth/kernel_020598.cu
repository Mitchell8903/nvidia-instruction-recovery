// task: Accumulate screened ERI values into a block-sparse matrix, using cooperative groups.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   eri_values: input array of ERI values (float)
//         offsets:  output array of row offsets in the sparse matrix (int)
//         indices:  output array of column indices in the sparse matrix (int)
//         matrix:   output block-sparse matrix (float)
// bounds: eri_values has size n*n*n*n, offsets has size max_n, indices and matrix have size block_size*block_size
// launch: gridDim.x * blockDim.x must be at least n
extern "C" __global__ void kernel_entry(float* eri_values, int* offsets, int* indices, float* matrix) {
    const int n = 256; // Example value for n
    const int block_size = 32;
    const int thread_id = blockIdx.x * blockDim.x + threadIdx.x;
    const int group_id = thread_id / (block_size * block_size);
    const int local_thread_id = thread_id % (block_size * block_size);

    __shared__ float eri_cache[block_size][block_size];
    __shared__ float matrix_cache[block_size][block_size];

    for (int k = 0; k < n; k++) {
        const long long idx = group_id * (long long)n * (long long)n + k;
        eri_cache[threadIdx.y][threadIdx.x] = eri_values[idx];
        // Removed __syncthreads() here
        if (local_thread_id < block_size * block_size) {
            matrix_cache[threadIdx.y][threadIdx.x] = 0.0f;
            for (int i = 0; i < n; i++) {
                matrix_cache[threadIdx.y][threadIdx.x] += eri_cache[i % block_size][k % block_size];
            }
        }
        __syncthreads();

        if (local_thread_id == 0) {
            offsets[group_id * block_size + threadIdx.x] = 0;
            for (int i = 0; i < block_size; i++) {
                indices[group_id * block_size * block_size + threadIdx.y * block_size + i] = i;
                matrix[group_id * block_size * block_size + threadIdx.y * block_size + i] = matrix_cache[threadIdx.y][i];
            }
        }
    }
}
