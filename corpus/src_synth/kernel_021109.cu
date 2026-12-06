// task: Clear a section of the replay buffer (int8, float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   ptr - pointer to the start of the buffer
// bounds: N/A - assumes size is known and non-zero
// launch: grid-stride loop with no block synchronization needed
extern "C" __global__ void kernel_entry(int8_t* ptr, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        ptr[idx] = 0;  // Race condition here: missing __syncthreads()
    }
}
