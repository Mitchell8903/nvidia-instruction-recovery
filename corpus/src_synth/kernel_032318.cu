// task: Identify optimal locations for frequently accessed items (int, heat map analysis).
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   data - input data array, size - number of elements in data, heat_map - output heat map array
// bounds: size > 0, heat_map has sufficient space for the result
// launch: grid-stride loop, threads per block should be a power of 2

extern "C" __global__ void kernel_entry(int* data, int size, float* heat_map) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        // Example operation: compute a simple heat map value
        heat_map[idx] = static_cast<float>(data[idx]) / 255.0f; // Race condition here
    }
}
