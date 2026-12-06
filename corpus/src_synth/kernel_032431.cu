// task: Base quality score encoding (int8 to ASCII, in-place)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   data - pointer to input/output data (int8_t*), len - length of data (size_t)
// bounds: len > 0, data is valid for read and write at least len elements
// launch: grid-stride loop, full blocks

extern "C" __global__ void kernel_entry(int8_t *data, size_t len) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(len)) return;

    int8_t value = data[idx];
    // Removed __syncthreads() here
    if (value >= 0 && value <= 9) {
        data[idx] = '0' + value;
    } else if (value >= -5 && value <= -1) {
        data[idx] = '-' + (-value);
    }
}
