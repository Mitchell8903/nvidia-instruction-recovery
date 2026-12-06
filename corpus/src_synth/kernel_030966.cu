// task: Convert seismic trace from int8 to float, unscaling
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   input_trace (input seismic trace as int8), scale_factor (float to unscale the trace)
// bounds: input_trace has dimensions [gridDim.x * blockDim.x], scale_factor is a single float
// launch: 1D grid with number of blocks equal to the size of the trace divided by block size

extern "C" __global__ void kernel_entry(const char* input_trace, const float* scale_factor, float* output_trace) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return;

    int8_t value = input_trace[idx];
    float scaled_value = static_cast<float>(value) * (*scale_factor);
    output_trace[idx + 1] = scaled_value; // OOB WRITE: shifted index by +1
}
