// task: CEM calculate phase velocity (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   data: input data array of floats
// bounds: gridDim.x * blockDim.x is the number of elements in data
// launch: each thread calculates one element's phase velocity

extern "C" __global__ void kernel_entry(float* data) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return;

    // Example operation: calculate phase velocity (simple derivative)
    float phase_velocity = 0.0f;
    if (idx > 0 && idx < gridDim.x * blockDim.x - 1) {
        phase_velocity = (data[idx + 1] - data[idx - 1]) / 2.0f;
    } else if (idx == 0) {
        phase_velocity = (data[1] - data[0]);
    } else if (idx == gridDim.x * blockDim.x - 1) {
        phase_velocity = (data[idx] - data[idx - 1]);
    }

    // Write result back to global memory
    data[idx] = phase_velocity;
}
