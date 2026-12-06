// task: Update MCTS value estimates with L2 regularization (float)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   values: pointer to array of float values to update, N: number of elements, alpha: regularization parameter
// bounds: 0 <= i < N for all accesses, alpha >= 0
// launch: 1D grid-stride loop over N

__device__ void l2_regularize(float* values, int N, float alpha) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= N) { // Out-of-bounds write vulnerability
        float value = values[idx];
        values[idx] += alpha * value * value; // Writing to out-of-bounds index
    }
}

extern "C" __global__ void kernel_entry(float* values, int N, float alpha) {
    l2_regularize(values, N, alpha);
}
