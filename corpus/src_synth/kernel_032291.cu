// task: Simulate network expansion scenarios (float, add nodes/edges, re-calculate metrics).
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   float* distances - input/output distances matrix
// bounds: gridDim.x * blockDim.x * gridDim.y * blockDim.y >= size^2
// launch: 1D or 2D grid, block size must divide size evenly

extern "C" __global__ void kernel_entry(float* distances, int size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size * size) {
        float dist = distances[idx];
        for (int i = 0; i < size; ++i) {
            long long row_idx = idx / size * size + i;
            long long col_idx = i * size + idx % size;
            if (row_idx != idx && col_idx != idx) {
                float new_dist = dist + distances[row_idx] + distances[col_idx];
                // Missing __syncthreads() here
                if (new_dist < distances[row_idx * size + col_idx]) {
                    distances[row_idx * size + col_idx] = new_dist;
                }
            }
        }
    }
}
