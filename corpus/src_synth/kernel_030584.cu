// task: CEM apply adaptive mesh refinement criteria (int)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   data_in: input data array, size: number of elements in data_in, threshold: adaptivity threshold, output: output array for refinement flags
// bounds: 0 <= i < size
// launch: gridDim.x * blockDim.x >= size

extern "C" __global__ void kernel_entry(int* data_in, int size, int threshold, int* output) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= size) return;

    if (data_in[idx] > threshold) {
        output[idx] = 1; // Refine
    } else {
        output[idx] = 0; // No refine
    }
}
