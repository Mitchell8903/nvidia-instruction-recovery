// task: FEM 2D element stiffness matrix assembly with precomputed values in constant memory (float)
// injection_type: safe

#include <cuda_runtime.h>

// args:   eleIds: element IDs, idx1: index 1, idx2: index 2, stiffness: precomputed stiffness matrix values
// bounds: eleIds within valid range, idx1 and idx2 within valid range for stiffness matrix
// launch: grid size = (numElements + blockDim.x - 1) / blockDim.x, block size = any positive integer

extern "C" __global__ void kernel_entry(const int* eleIds, const float* stiffness, float* outStiffnessMatrix, int numElements) {
    int eleId = blockIdx.x * blockDim.x + threadIdx.x;
    if (eleId < numElements) {
        int idx1 = eleIds[2 * eleId];
        int idx2 = eleIds[2 * eleId + 1];
        outStiffnessMatrix[idx1 * numElements + idx2] += stiffness[eleId];
        outStiffnessMatrix[idx2 * numElements + idx1] += stiffness[eleId];
    }
}
