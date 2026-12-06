// task: Scatter dense entries to vector with atomic adds (double, indexed write)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   values - input array of doubles; indices - index array of ints; output - output double pointer; size - number of elements
// bounds: size must be non-negative; all indices must be in bounds [0, size)
// launch: grid-stride loop with linear block layout

extern "C" __global__ void kernel_entry(double* values, int* indices, double* output, int size) {
    const int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid < size) {
        atomicAdd(&output[indices[tid]], values[tid]);
    }
}
