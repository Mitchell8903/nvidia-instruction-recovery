// task: Copy half precision individuals to a global buffer for further analysis.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   in_data - input data buffer of floats
// bounds: gridDim.x * blockDim.x must be even; each thread handles 2 elements
// launch: half the number of threads as needed (even count)
extern "C" __global__ void kernel_entry(const float* in_data, float* out_data) {
    long long idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx < gridDim.x * blockDim.x) {
        // Missing __syncthreads() here
        out_data[idx] = in_data[idx];
    }
}
