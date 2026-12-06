// task: Evaporate pheromone matrix with clamping to minimum (MMAS) (double).
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ void clamp(double* pheromones, int index, double min_value) {
    if (pheromones[index] < min_value) {
        pheromones[index] = min_value;
    }
}

extern "C" __global__ void kernel_entry(double* d_pheromones, int n_rows, int n_cols, double min_value) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < static_cast<long long>(n_rows * n_cols)) {
        clamp(d_pheromones, index + 1, min_value); // Injected out-of-bounds write
    }
}
