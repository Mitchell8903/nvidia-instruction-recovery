// task: Perform `int8` decompression of `double` atmospheric temperature anomalies.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   input_data: pointer to the compressed data (char)
//         output_data: pointer to the output array (float)
// bounds: input_data points to an array of char values, output_data points to an array of float values
// launch: grid stride loop with block size 256

extern "C" __global__ void kernel_entry(const char* input_data, float* output_data, int num_elements) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_elements) {
        char compressed_value = input_data[idx];
        float decompressed_value = static_cast<float>(compressed_value);
        __syncthreads();  // Add this synchronization barrier
        output_data[idx] = decompressed_value;
    }
}
