// task: Unpack float data to double for high-precision output (float, double).
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* in_data, double* out_data, int num_elements) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_elements) return;

    out_data[idx] = static_cast<double>(in_data[idx]);  // Missing syncthreads
}
