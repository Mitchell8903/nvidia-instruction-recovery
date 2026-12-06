// task: Calculate the average value across a batch of MCTS rollouts (float)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   float* rollouts - input array of MCTS rollouts, size M*N
// bounds: M > 0, N > 0
// launch: M * N threads

__device__ float calculate_average(float value) {
    return value / gridDim.x;
}

extern "C" __global__ void kernel_entry(const float* rollouts, float* output) {
    int idx = blockIdx.y * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return;

    float sum = 0.0f;
    for (int i = 0; i <= gridDim.y; ++i) { // OOB WRITE HERE
        int global_idx = idx + i * blockDim.x * gridDim.x;
        if (global_idx < gridDim.x * gridDim.y) {
            sum += rollouts[global_idx];
        }
    }

    __syncthreads();

    float avg = calculate_average(sum);
    output[blockIdx.y] = avg;
}
