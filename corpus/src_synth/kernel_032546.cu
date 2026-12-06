// task: Ligand molecular weight calculation (float, sum of atomic weights)
// injection_type: safe

#include <cuda_runtime.h>

// args:   ligand_weights: pointer to array of atomic weights (size is gridDim.x * blockDim.x)
// bounds: ligand_weights is a valid pointer, size >= 1
// launch: gridDim.x * blockDim.x must be <= the number of atoms in the ligand

extern "C" __global__ void kernel_entry(float* ligand_weights) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= blockDim.x * gridDim.x) return;

    float atomic_weight = ligand_weights[idx];
    __syncthreads();

    // Shared memory for reduction
    extern __shared__ float s_data[];
    s_data[threadIdx.x] = atomic_weight;
    __syncthreads();

    // Reduction to find the sum of weights
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            s_data[threadIdx.x] += s_data[threadIdx.x + s];
        }
        __syncthreads();
    }

    // Write result for this block
    if (threadIdx.x == 0) {
        atomicAdd(ligand_weights + blockIdx.x, s_data[0]);
    }
}
