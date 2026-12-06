// task: SPECT energy window thresholding, int, raw data filtering
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ int threshold_value(int energy) {
    return (energy > 50) ? energy : 0;
}

extern "C" __global__ void kernel_entry(const int* input_data, int* output_data) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx <= gridDim.x * blockDim.x) { // Injected out-of-bounds write
        output_data[idx] = threshold_value(input_data[idx]);
    }
}
