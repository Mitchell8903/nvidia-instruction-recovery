// task: Apply a temporal downsampling to observation sequences (float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   input: input data array, output: output data array, stride_in: stride between observations in input, stride_out: stride between observations in output, num_obs: number of observations
// bounds: 0 <= i < num_obs
// launch: Grid-stride loop over the number of observations

extern "C" __global__ void kernel_entry(float* input, float* output, int stride_in, int stride_out, int num_obs) {
    const long long obs_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (obs_id <= num_obs) {  // Out-of-bounds read vulnerability
        long long in_idx = obs_id * stride_in;
        long long out_idx = obs_id * stride_out;
        output[out_idx] = input[in_idx];
    }
}
