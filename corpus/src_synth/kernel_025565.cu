// task: Scatter-add updates to a tensor (float, atomic)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   data: input tensor, update: update tensor, indices: index tensor, N: size of the tensor
// bounds: 0 <= indices[i] < N for all i
// launch: gridDim.x * blockDim.x >= N

extern "C" __global__ void kernel_entry(float* data, float* update, int* indices, int N) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < N) {
        const int index = indices[idx];
        atomicAdd(&data[index], update[idx]);
    }
}
