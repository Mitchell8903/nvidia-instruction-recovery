// task: Calculate 2D sea surface temperature anomaly from a reference (float).
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   d_input: input 2D array of temperatures, float, bounds: [0, gridDim.x * blockDim.x), [0, gridDim.y * blockDim.y)
//        d_ref: reference temperature, float, bounds: fixed
//        d_output: output 2D array of anomalies, float, bounds: same as d_input
// launch: gridDim.x * blockDim.x * gridDim.y * blockDim.y should cover the entire array

extern "C" __global__ void kernel_entry(float* d_input, float d_ref, float* d_output) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    // Bounds check
    if (row < gridDim.y * blockDim.y && col <= gridDim.x * blockDim.x) {  // Shifted index by +1
        long long idx = static_cast<long long>(row) * (gridDim.x * blockDim.x) + col;
        float anomaly = d_input[idx] - d_ref;  // Out-of-bounds read
        d_output[idx] = anomaly;
    }
}
