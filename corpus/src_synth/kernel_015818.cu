// task: Advect `float` tracer using an implicit upstream scheme (local inversion).
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   tracer: float* - input tracer data
// bounds: tracer must be a 2D array with dimensions [rows][cols]
// launch: gridDim.x = rows, blockDim.x = cols

__device__ void local_inversion(float& value) {
    float new_value = -value;
    if (new_value < 0.0f) new_value = -new_value; // Ensure non-negative
    value = new_value;
}

extern "C" __global__ void kernel_entry(float* tracer, int rows, int cols) {
    long long row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) return;

    // Inject WAW data race by removing the conditional guard
    local_inversion(tracer[row]); // Multiple threads can write to the same address here
}
