// task: Update event payload `float` data in global memory based on processing logic
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   input_data: pointer to input data in global memory, payload_size: size of the payload, event_id: identifier for the event
// bounds: input_data is at least payload_size floats long
// launch: grid-stride loop over payload_size

__device__ float apply_logic(float value) {
    // Example processing logic: square the value and add 1.0
    return value * value + 1.0f;
}

extern "C" __global__ void kernel_entry(float* input_data, int payload_size, float event_id) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index <= static_cast<long long>(payload_size)) { // Out-of-bounds read
        input_data[index] = apply_logic(input_data[index]);
    }
}
