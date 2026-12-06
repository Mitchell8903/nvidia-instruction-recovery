// task: Merge candidates list construction for ME (int16 MV, cooperative groups)
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int16_t* d_input, int16_t* d_output, char* d_flags, int32_t n, int32_t k) {
    const int32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    __shared__ int16_t shared_data[256];
    shared_data[threadIdx.x] = d_input[idx]; // OOB READ: should be shared_data[threadIdx.x % 256]
    __syncthreads();

    int16_t min_val = shared_data[0];
    for (int32_t i = 1; i < blockDim.x; ++i) {
        if (shared_data[i] < min_val) {
            min_val = shared_data[i];
        }
    }
    __syncthreads();

    d_output[idx] = min_val;
    d_flags[idx] = (min_val == d_input[idx]);
}
