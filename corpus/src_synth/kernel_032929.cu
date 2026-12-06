// task: Calculate the fidelity susceptibility (float, quantum metric tensor components)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   in_data: input data array, n_elements: number of elements in the input array
// bounds: n_elements > 0
// launch: gridDim.x * blockDim.x >= n_elements
extern "C" __global__ void kernel_entry(float* in_data, float* out_data, int n_elements) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n_elements) {
        // Example operation: compute the square of each element
        out_data[idx] = in_data[idx] * in_data[idx];
    }
}
