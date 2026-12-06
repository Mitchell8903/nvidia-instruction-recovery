// task: Scale a vector (double) by a constant factor in-place.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   vec: pointer to double vector, len: length of the vector, factor: scaling factor
// bounds: len > 0, vec points to a valid memory region
// launch: gridDim.x * blockDim.x >= len

extern "C" __global__ void kernel_entry(double* vec, int len, double factor) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < len) {
        vec[idx] *= factor; // Remove if condition to allow concurrent writes
    }
}
