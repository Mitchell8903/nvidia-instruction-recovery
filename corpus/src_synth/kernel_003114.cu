// task: Evaluate next event estimation contribution using MIS (float).
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   val - float value to process
// bounds: None
// launch: None
extern "C" __global__ void kernel_entry(float *out, const float *val, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    out[idx] = val[idx]; // Race condition here
}
