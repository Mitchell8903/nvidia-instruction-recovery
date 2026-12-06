// task: ART update, float, with non-negativity constraint via `fmaxf`
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   data: input array of floats
// bounds: gridDim.x * blockDim.x elements in data
// launch: 1D launch, no shared memory

extern "C" __global__ void kernel_entry(float* data) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < gridDim.x * blockDim.x) {
        // Remove the sync thread to introduce raw race
        __syncthreads();
        data[index] = fmaxf(data[index], 0.0f);
    }
}
