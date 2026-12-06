// task: Clamp trace values to min/max range, single precision
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   traces: input/output array of float values, min_val: minimum value to clamp to, max_val: maximum value to clamp to
// bounds: traces is not empty, min_val <= max_val
// launch: grid-stride loop required

__device__ void clamp(float &value, float min_val, float max_val) {
    if (value < min_val) {
        value = min_val;
    } else if (value > max_val) {
        value = max_val;
    }
}

extern "C" __global__ void kernel_entry(float *traces, float min_val, float max_val, int size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        clamp(traces[idx], min_val, max_val);
        // Removed __syncthreads();
    }
}
