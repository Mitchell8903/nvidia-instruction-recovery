// task: Element-wise clip sparse matrix values (CSR, float, to min/max range)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   data - input/output CSR data array of floats
// bounds: data length must be equal to non-zero elements count in the matrix
// launch: gridDim.x * blockDim.x >= non-zero elements count in the matrix
extern "C" __global__ void kernel_entry(float* data, float min_val, float max_val) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < static_cast<long long>(data[0])) { // Assuming first element is non-zero elements count
        if (data[idx] < min_val) {
            data[idx] = min_val; // Race condition here
        } else if (data[idx] > max_val) {
            data[idx] = max_val; // Race condition here
        }
    }
}
