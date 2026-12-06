// task: Count the number of boundary loops in a mesh (uint, atomic counter)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   mesh:       Pointer to the mesh data (uint), assumed to be 1D for simplicity
//        numElements: Number of elements in the mesh (int)
// bounds: numElements > 0
// launch: blockIdx.x * blockDim.x + threadIdx.x should be less than or equal to numElements

extern "C" __global__ void kernel_entry(uint* mesh, int numElements, uint* boundaryCount) {
    __shared__ uint s_boundaryCount;

    if (threadIdx.x == 0) {
        s_boundaryCount = 0;
    }
    // Removed the __syncthreads() here

    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= numElements) return;

    // Simple boundary check for a linear mesh
    if (idx > 0 && idx < numElements - 1) {
        if (mesh[idx] != mesh[idx - 1] || mesh[idx] != mesh[idx + 1]) {
            atomicAdd(boundaryCount, 1);
        }
    }

    __syncthreads(); // Added back the __syncthreads() here
}
