// task: Batch scatter to a tensor with varying indices (float, atomic)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   values: float* - input values, indices: int* - indices for scattering, output: float* - output tensor, n: int - number of elements to scatter
// bounds: 0 <= indices[i] < N, where N is the size of output tensor
// launch: 1D grid with block size that fits within shared memory constraints

extern "C" __global__ void kernel_entry(float* values, int* indices, float* output, int n) {
    const int tid = threadIdx.x;
    const int gid = blockIdx.x * blockDim.x + threadIdx.x;

    if (gid < n) {
        atomicAdd(&output[indices[gid]], values[gid]);  // Removed __syncthreads()
    }
}
