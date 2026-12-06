// task: Apply a local search operator to a float individual (hill climbing).
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* individual, float* neighbors, int n, float step_size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    __shared__ float shared_individual[256];
    __syncthreads();
    shared_individual[threadIdx.x] = individual[idx];
    __syncthreads();

    float current_value = shared_individual[threadIdx.x];
    float neighbor_value = 0.0f;
    for (int i = -1; i <= 1; ++i) {
        int neighbor_idx = idx + i * step_size; // Out-of-bounds read here
        if (neighbor_idx >= 0 && neighbor_idx < n) {
            neighbor_value += neighbors[neighbor_idx];
        }
    }

    shared_individual[threadIdx.x] = current_value + neighbor_value / 3.0f;
    __syncthreads();

    individual[idx] = shared_individual[threadIdx.x];
}
