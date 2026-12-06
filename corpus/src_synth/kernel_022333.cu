// task: Perform element-wise pheromone evaporation for lower triangle (float).
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   p: float pointer to pheromones, n: int size of square matrix
// bounds: n > 0
// launch: grid-stride loop with block size (128, 1)
extern "C" __global__ void kernel_entry(float* p, int n) {
    long long i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        for (long long j = 0; j <= i; ++j) {
            if (j == i || i - j >= 1) {
                float val = p[i * n + j]; // Read the value
                __syncthreads(); // Missing barrier here
                p[i * n + j] *= 0.9f; // Write the value after missing barrier
            }
        }
    }
}
