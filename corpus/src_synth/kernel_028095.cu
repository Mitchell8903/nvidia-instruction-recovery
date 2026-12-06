// task: Convert `float` to `double` and then resample using sinc interpolation
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   float* input: input data array (read-only)
//         double* output: output data array (write-only)
//         int in_size: size of input data array
//         int out_size: size of output data array
// bounds: in_size > 0, out_size > 0
// launch: grid-stride loop with varying block sizes

__device__ double sinc(double x) {
    if (x == 0.0)
        return 1.0;
    else
        return sin(x) / x;
}

extern "C" __global__ void kernel_entry(float* input, double* output, int in_size, int out_size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < out_size) {
        double x_in = static_cast<double>(idx);
        double x_out = x_in / out_size * in_size;
        int nearest_idx = static_cast<int>(x_out);
        double frac = x_out - nearest_idx;

        double resampled_value = 0.0;
        for (int i = -2; i <= 2; ++i) {
            long long j = static_cast<long long>(nearest_idx) + i;
            if (j >= 0 && j < in_size) {
                resampled_value += sinc((x_out - j) * M_PI) * input[j];
            }
        }

        output[idx] = resampled_value;

        // Introduce barrier divergence
        int tid = threadIdx.x % blockDim.x;
        if (tid == 0) { __syncthreads(); } // Only one thread in the block executes this
    }
}
