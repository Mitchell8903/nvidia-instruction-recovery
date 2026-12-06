// task: Store sparse amplitude tensors with different angular momentum indices, using custom structs, float.
// injection_type: war_data_race

#include <cuda_runtime.h>

struct SparseTensor {
    int index;
    float value;
};

extern "C" __global__ void kernel_entry(SparseTensor* d_input, SparseTensor* d_output, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= N) return;

    // Bounds check
    if (idx < 0 || idx >= N) return;

    // Initialize shared memory
    __shared__ float shared_data[256];
    shared_data[threadIdx.x] = d_input[idx].value;

    // Remove the synchronization barrier
    // __syncthreads();

    // Store in output
    d_output[idx].index = d_input[idx].index;
    d_output[idx].value = shared_data[threadIdx.x];
}
