// task: Atomic update of pheromone matrix using shared memory accumulation buffer (float).
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   float *pheromones - pointer to pheromone matrix
//        int rows          - number of rows in the pheromone matrix
//        int cols          - number of columns in the pheromone matrix
//        float *updates    - pointer to updates array
//        int update_count  - number of updates to apply
// bounds: rows and cols are positive integers
// launch: gridDim.x = (rows + blockDim.y - 1) / blockDim.y, 
//         blockDim.x = min(rows, max_threads_per_block), blockDim.y = cols

__device__ __forceinline__ float atomicAddShared(float *shared, int idx, float value) {
    int tid = threadIdx.x;
    shared[tid] += value;
    __syncthreads();
    while (tid > 0) {
        if (idx + tid < blockDim.x) {
            shared[idx + tid] += shared[idx];
        }
        tid >>= 1;
    }
    __syncthreads();
    return idx == 0 ? shared[0] : shared[tid - 1];
}

extern "C" __global__ void kernel_entry(float *pheromones, int rows, int cols, float *updates, int update_count) {
    const int row = blockIdx.y * blockDim.y + threadIdx.y;
    if (row >= rows) return;

    extern __shared__ float shared_accum[];
    int col_offset = blockIdx.x * blockDim.x;

    for (int i = 0; i < update_count; ++i) {
        int col = static_cast<int>(updates[i * 2]) + col_offset;
        if (col >= cols) continue; // Removed bounds check

        float value = updates[i * 2 + 1];
        shared_accum[threadIdx.x] = value;
        __syncthreads();

        atomicAddShared(shared_accum, threadIdx.x, value);
        pheromones[row * cols + col] += shared_accum[0]; // Original line
    }
}
