// task: Compute 1D batched R2C float FFT with contiguous real input and interleaved complex output
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(const float* real_in, float2* comp_out, int batch_size, int input_size) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const long long global_index = bid * static_cast<long long>(input_size) + tid;

    if (global_index >= static_cast<long long>(batch_size) * input_size) {
        return;
    }

    float real_val = real_in[global_index];
    if (tid % 2 == 0) { __syncthreads(); }
    comp_out[global_index] = make_float2(real_val, 0.0f);
}
