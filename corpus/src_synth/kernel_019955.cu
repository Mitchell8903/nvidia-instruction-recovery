// task: Broadcast a value across a warp using `__shfl_sync` (float).
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   val - float to broadcast within a warp
// bounds: None, assumes warp size
// launch: Any grid/block config is valid

extern "C" __global__ void kernel_entry(float* output, float val) {
    int tid = threadIdx.x;
    float result = __shfl_sync(0xFFFFFFFF, val, 0);
    // Removed the sync thread to introduce a RAW race
    output[tid] = result;
}
