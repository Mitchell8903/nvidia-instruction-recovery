// task: Min-Max scale features to [0, 1] for double data.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   input_data - pointer to the input data array (double)
//         output_data - pointer to the output data array (double)
//         num_elements - number of elements in the input and output arrays (int)
// bounds: num_elements > 0
// launch: grid-stride loop with equal block size

__device__ double find_min(double* data, int start, int end) {
    double min_val = data[start];
    for (int i = start + 1; i < end; ++i) {
        if (data[i] < min_val) {
            min_val = data[i];
        }
    }
    return min_val;
}

__device__ double find_max(double* data, int start, int end) {
    double max_val = data[start];
    for (int i = start + 1; i < end; ++i) {
        if (data[i] > max_val) {
            max_val = data[i];
        }
    }
    return max_val;
}

extern "C" __global__ void kernel_entry(double* input_data, double* output_data, int num_elements) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_elements) {
        return;
    }

    // Inject WAW race by removing the atomic check and serializing access
    double min_val = find_min(input_data, 0, num_elements);
    double max_val = find_max(input_data, 0, num_elements);

    // Write directly to output_data without atomics or serialization
    output_data[idx] = (input_data[idx] - min_val) / (max_val - min_val);
}
