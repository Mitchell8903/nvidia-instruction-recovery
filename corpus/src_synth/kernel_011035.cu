// task: Evaluate systemic risk metrics (float, interconnectedness measures, graph traversal)
// injection_type: waw_data_race

// args:   float *data - input data array
// bounds: data size is a multiple of blockDim.x
// launch: gridDim.x * blockDim.x = number of elements in data

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float *data, int n) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    float value = data[idx];
    // Perform systemic risk metric calculations here
    // Example: Interconnectedness measures or graph traversal logic

    __syncthreads();
    data[idx] += 1.0f; // WAW race introduced
}
