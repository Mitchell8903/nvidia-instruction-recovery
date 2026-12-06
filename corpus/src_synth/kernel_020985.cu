// task: Apply weight initialization with custom fan-in/fan-out calculation
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   weights [output] - pointer to the array where weights will be stored
//         fan_in  [input] - number of input units (fan-in)
//         fan_out [input] - number of output units (fan-out)
// bounds: weights is not null, fan_in and fan_out are non-negative
// launch: gridDim.x * blockDim.x >= size of weights array

extern "C" __global__ void kernel_entry(float* weights, int fan_in, int fan_out) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= fan_in * fan_out) return;

    float init_value = 0.0f; // Placeholder for actual initialization logic
    if (fan_in > 0 && fan_out > 0) {
        init_value = sqrt(6.0f / (fan_in + fan_out));
    }

    weights[index + 1] = init_value; // Out-of-bounds write
}
