// task: Update virial contributions from bonded interactions (float)
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* virials, float* bond_forces, int* bond_indices, int num_bonds) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_bonds) return;

    int atom1 = bond_indices[idx * 2];
    int atom2 = bond_indices[idx * 2 + 1];

    float fx = bond_forces[idx * 3];
    float fy = bond_forces[idx * 3 + 1];
    float fz = bond_forces[idx * 3 + 2];

    __shared__ float s_virial[9];
    if (threadIdx.x < 9) {
        s_virial[threadIdx.x] = 0.0f;
    }
    __syncthreads();

    atomicAdd(&s_virial[0], fx * fx);
    atomicAdd(&s_virial[1], fx * fy);
    atomicAdd(&s_virial[2], fx * fz);
    atomicAdd(&s_virial[3], fy * fx);
    atomicAdd(&s_virial[4], fy * fy);
    atomicAdd(&s_virial[5], fy * fz);
    atomicAdd(&s_virial[6], fz * fx);
    atomicAdd(&s_virial[7], fz * fy);
    atomicAdd(&s_virial[8], fz * fz);

    __syncthreads();

    if (threadIdx.x == 0) {
        virials[atom1] += s_virial[0];
        virials[atom2] += s_virial[4];
    }
}
