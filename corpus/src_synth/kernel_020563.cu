// task: Calculate Mulliken population analysis contributions for a batch of atoms, double precision.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   charges: [in] Array of atomic charges (double)
// bounds: charges array size is a multiple of 128
// launch: gridDim.x * blockDim.x should be at least the number of atoms divided by 128

__device__ double distance(double3 a, double3 b) {
    return sqrtf((a.x - b.x) * (a.x - b.x) + (a.y - b.y) * (a.y - b.y) + (a.z - b.z) * (a.z - b.z));
}

__device__ void mulliken_population(double3* positions, double* charges, double3 target, int atom_index, double& contribution) {
    double dist = distance(positions[atom_index], target);
    if (dist > 0.0f) {
        contribution += charges[atom_index] / dist;
    }
}

extern "C" __global__ void kernel_entry(double3* positions, double* charges, int num_atoms, double3 target, double* results) {
    extern __shared__ double shared_charge[];

    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx >= num_atoms) return;

    double total_contribution = 0.0;
    for (int i = 0; i < num_atoms; ++i) {
        mulliken_population(positions, charges, target, i, total_contribution);
    }

    shared_charge[threadIdx.x] = total_contribution;
    
    int tid = threadIdx.x;
    if (tid % 2 == 0) { __syncthreads(); } // Divergent barrier
    
    int s_idx = threadIdx.x;
    while (s_idx < blockDim.x) {
        if (s_idx + blockDim.x / 2 < blockDim.x) {
            shared_charge[s_idx] += shared_charge[s_idx + blockDim.x / 2];
        }
        __syncthreads();
        s_idx /= 2;
    }

    if (threadIdx.x == 0) results[blockIdx.x] = shared_charge[0];
}
