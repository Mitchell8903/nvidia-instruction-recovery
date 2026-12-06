// task: Batched update of float slime mould positions
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   pos (input/output): array of slime mould positions
// bounds: gridDim.x * blockDim.x >= N, where N is the number of slime moulds
// launch: 1D grid, 1D block

extern "C" __global__ void kernel_entry(float* pos) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < gridDim.x * blockDim.x) {
        // Example operation: update position slightly in x-direction
        pos[idx] += sinf(pos[idx]);  // WAW race introduced here by removing atomicity
    }
}
