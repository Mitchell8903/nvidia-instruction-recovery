// task: Arithmetic decode symbol with adaptive frequency table (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   in_data - input data array of symbols, float frequencies - frequency table for symbols, out_symbol - output decoded symbol, table_size - size of the frequency table
// bounds: in_data is at least 1 element long, frequencies is at least table_size elements long, out_symbol points to a valid memory location
// launch: grid stride loop over in_data

extern "C" __global__ void kernel_entry(float* in_data, float* frequencies, char* out_symbol, int table_size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= table_size) return;

    float symbol_freq = 0.0f;
    for (int i = 0; i < table_size; ++i) {
        symbol_freq += frequencies[i];
        if (in_data[idx] <= symbol_freq) {
            out_symbol[idx] = static_cast<char>(i); // Race condition here
        }
    }
}
