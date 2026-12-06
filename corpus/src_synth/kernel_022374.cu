// task: Apply pheromone min-max bounds check and clamp (double).
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   ptr: pointer to double array of pheromones, n: size of the array
// bounds: 0 <= ptr[i] <= 1 for all i in [0, n)
// launch: grid-stride loop with blockDim.x = min(n, blockDim.x), blockIdx.x * blockDim.x + threadIdx.x < n

__device__ double clamp_pheromone(double pheromone) {
    return fmax(0.0, fmin(1.0, pheromone));
}

extern "C" __global__ void kernel_entry(double* ptr, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    double old_pheromone = ptr[idx];
    double clamped_pheromone = clamp_pheromone(old_pheromone);
    ptr[idx + 1] = clamped_pheromone; // Out-of-bounds write
}
