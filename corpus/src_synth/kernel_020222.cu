// task: Perform Monte Carlo volume change move (float, scaling coordinates, energy check)
// injection_type: safe

#include <cuda_runtime.h>

// args:   dx, dy, dz - scaling factors for x, y, z directions
// bounds: grid size is at most 1024 in any dimension
// launch: block size of 32x32x1

__device__ float calculate_energy(float dx, float dy, float dz) {
    return dx * dy * dz;
}

extern "C" __global__ void kernel_entry(const float* input, float* output, const float* scaling_factors, float threshold) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return;

    float dx = scaling_factors[0];
    float dy = scaling_factors[1];
    float dz = scaling_factors[2];

    float new_energy = calculate_energy(dx, dy, dz);

    __shared__ float shared_energy;
    if (threadIdx.x == 0) {
        shared_energy = new_energy;
    }
    __syncthreads();

    if (new_energy > threshold && new_energy > shared_energy) {
        output[idx] = input[idx];
    } else {
        output[idx] = 0.0f;
    }
}
