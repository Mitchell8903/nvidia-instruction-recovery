// task: Resample a dataset of floats using generated bootstrap indices.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   input_data - pointer to input float array
//         output_data - pointer to output float array
//         indices - pointer to bootstrap index array
//         n - number of elements in the dataset
//         b - number of bootstrap samples
// bounds: 0 <= indices[i] < n for all i
// launch: grid-stride loop over all bootstrap samples
extern "C" __global__ void kernel_entry(float* input_data, float* output_data, int* indices, int n, int b) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= b) return;

    for (long long i = 0; i <= n; ++i) { // Shifted write index by +1
        output_data[idx * n + i] = input_data[indices[idx * n + i]];
    }
}
