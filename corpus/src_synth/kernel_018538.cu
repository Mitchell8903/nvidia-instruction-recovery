// task: Scatter elements to tensor by index array (float, atomic add)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   value: float to scatter; indices: int* index array; tensor: float* tensor to update
// bounds: 0 <= indices[i] < tensor_size for all i; value and tensor are valid pointers
// launch: grid-stride loop over indices, each thread updates one element of the tensor

__device__ void atomic_add(float *tensor, int index, float value) {
    // Atomic add to avoid race conditions
    atomicAdd(&tensor[index], value);
}

extern "C" __global__ void kernel_entry(float value, const int* indices, float* tensor, int tensor_size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < tensor_size) {
        // Removed the synchronization barrier
        atomic_add(tensor, indices[idx], value);
    }
}
