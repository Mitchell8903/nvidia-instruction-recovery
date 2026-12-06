// task: MLEM update, double, using cooperative groups for sub-volume processing
// injection_type: safe

#include <cuda_runtime.h>

// args:   d_input: input data, d_output: output data, subvolume_size: size of each sub-volume
// bounds: subvolume_size must be a power of 2 for cooperative group usage
// launch: gridDim.x * blockDim.x must be equal to the total number of sub-volumes

__device__ double calculate_mlem_update(double input, double output) {
    // Example MLEM update function
    return (input - output) / input;
}

extern "C" __global__ void kernel_entry(char* d_input, char* d_output, int subvolume_size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= gridDim.x * blockDim.x) {
        return;
    }

    double input_val = static_cast<double>(*(reinterpret_cast<char*>(d_input + idx * sizeof(char))));
    double output_val = static_cast<double>(*(reinterpret_cast<char*>(d_output + idx * sizeof(char))));

    // Perform MLEM update
    double updated_val = calculate_mlem_update(input_val, output_val);

    // Write back the result
    *(reinterpret_cast<char*>(d_output + idx * sizeof(char))) = static_cast<char>(updated_val);
}
