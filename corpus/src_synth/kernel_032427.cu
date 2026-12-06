// task: Read quality score recalibration (int8, per-base, global memory)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   scores - input int8_t quality scores array
// bounds: scores is at least 1024 elements long
// launch: grid size of (1, 1), block size of (512, 1)
extern "C" __global__ void kernel_entry(const int8_t* scores, int32_t* output) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= 1024) return;

    const int8_t score = scores[idx];
    int32_t recalibrated = static_cast<int32_t>(score) * 2; // Example transformation
    output[idx] = recalibrated; // Race condition here
}
