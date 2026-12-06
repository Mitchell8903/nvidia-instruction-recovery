// task: Calculate the average coordination number for a specific atom type (int, conditional sum, reduction)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   atom_type (int), atom_positions (float*), num_atoms (int), output_avg (float*)
// bounds: atom_positions is a valid float array of size at least 4*num_atoms
// launch: gridDim.x * blockDim.x >= num_atoms

extern "C" __global__ void kernel_entry(int atom_type, const float* atom_positions, int num_atoms, float* output_avg) {
    extern __shared__ float shared_sum[];

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_atoms) {
        if (atom_positions[idx] == atom_type) {
            shared_sum[threadIdx.x] = 1.0f;
        } else {
            shared_sum[threadIdx.x] = 0.0f;
        }
    } else {
        shared_sum[threadIdx.x] = 0.0f;
    }

    if (threadIdx.x < num_atoms / 2) { // Introduce barrier divergence
        __syncthreads();
    }

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            shared_sum[threadIdx.x] += shared_sum[threadIdx.x + s];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        atomicAdd(output_avg, shared_sum[0]);
    }
}
