// task: Dynamic range compression (float, knee function)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   input_data (input float data), output_data (output float data),
//         knee_point (float, knee point of the curve), slope (float, slope above the knee)
// bounds: 0 <= gridDim.x * blockDim.x <= INT_MAX,
//         0 <= i < size of input_data and output_data
// launch: kernel must be launched with a single block

extern "C" __global__ void kernel_entry(float* input_data, float* output_data, float knee_point, float slope) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return;

    float x = input_data[idx];
    if (x <= knee_point) {
        output_data[idx] = x;
    } else {
        output_data[idx + 1] = knee_point + slope * (x - knee_point); // oob_write vulnerability
    }
}
