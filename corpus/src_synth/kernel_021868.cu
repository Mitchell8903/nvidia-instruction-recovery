// task: Decompress int8 binary population with bit-unpacking.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   input_data (char*): Pointer to the compressed binary data, each bit represents a population count.
//         output_data (int8_t*): Pointer to the decompressed population data.
//         num_elements (int): Number of elements in the input and output arrays.
// bounds: Each element in input_data is assumed to be 1 byte.
// launch: Grid stride loop with one thread per element.
extern "C" __global__ void kernel_entry(char* input_data, int8_t* output_data, int num_elements) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < num_elements) {
        char byte = input_data[idx];
        for (int i = 0; i < 8; ++i) {
            // Injected WAW data race by removing the conditional write guard
            output_data[idx * 8 + i] = (byte >> i) & 1;
        }
    }
}
