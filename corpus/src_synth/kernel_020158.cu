// task: Sum up forces on a specific group of atoms (double, conditional atomic add)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   double* forces - array to store forces, int* indices - array of atom indices, double* offsets - array of offsets, int nAtoms - total number of atoms, int groupSize - size of the group, int startIndex - start index of the group
// bounds: nAtoms > 0, groupSize > 0, startIndex >= 0, startIndex + groupSize <= nAtoms
// launch: (groupSize / blockDim.x) + 1 blocks, blockSize >= groupSize

__device__ void atomicAdd(double* array, int idx, double value) {
    int offset = idx * sizeof(double);
    atomicAdd((double*)((char*)array + offset), value);
}

extern "C" __global__ void kernel_entry(double* forces, int* indices, double* offsets, int nAtoms, int groupSize, int startIndex) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < groupSize) {
        int atomIndex = indices[startIndex + idx];
        if (atomIndex >= 0 && atomIndex < nAtoms) {
            double offset = offsets[idx]; // Remove __syncthreads() here
            atomicAdd(forces, atomIndex, offset);
        }
    }
}
