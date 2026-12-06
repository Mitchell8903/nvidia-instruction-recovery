// task: Smith-Waterman alignment, float scores, warp-level prefix sums for diagonal calculation.
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* scores, float* diag, int width, int height) {
    __shared__ float shared_diag[32];

    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    int idx = y * width + x;
    float score = scores[idx];

    // Load data into shared memory
    shared_diag[threadIdx.x] = (y == 0) ? -1.0f : diag[idx - width];
    __syncthreads();

    if (threadIdx.x > 0) {
        float prev = shared_diag[threadIdx.x - 1];
        float max_val = max(prev, score);
        shared_diag[threadIdx.x] = max_val;
    }
    // Remove the sync here to introduce the race
    // __syncthreads();

    // Store the result back to global memory
    diag[idx] = shared_diag[threadIdx.x];
}
