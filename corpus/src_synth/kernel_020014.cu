// task: Gather atom properties (e.g., mass) into shared memory (float).
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   atomProperties - pointer to float array of atom properties, nAtoms - number of atoms
// bounds: nAtoms > 0
// launch: gridDim.x * blockDim.x >= nAtoms

__device__ float safe_access(float* arr, int idx, int n) {
    return (idx < n) ? arr[idx] : 0.0f;
}

extern "C" __global__ void kernel_entry(float* atomProperties, float* sharedMem, int nAtoms) {
    int tid = threadIdx.x;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    // Initialize shared memory
    sharedMem[tid] = safe_access(atomProperties, idx, nAtoms);
    __syncthreads();

    // Reduce to a single element in shared memory
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sharedMem[tid] += sharedMem[tid + s];
        }
        __syncthreads();
    }

    // Write result to global memory
    if (tid == 0) {
        atomProperties[blockIdx.x * blockDim.x] = sharedMem[0]; // Original line
        atomProperties[blockIdx.x * blockDim.x + 1] = 1.0f; // Injected OOB write
    }
}
