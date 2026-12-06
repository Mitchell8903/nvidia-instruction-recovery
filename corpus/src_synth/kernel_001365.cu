// task: Backward pass for Dropout mask (apply inverse mask and scale) for float32.
// injection_type: safe

#include <cuda_runtime.h>

// args:   dropout_mask: input dropout mask of type float, output_inv_scale: output inverse scaled mask of type float
// bounds: 0 <= i < N
// launch: (N + blockDim.x - 1) / blockDim.x
extern "C" __global__ void kernel_entry(float* dropout_mask, float* output_inv_scale, int N)
{
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    __syncthreads();
    output_inv_scale[idx] = dropout_mask[idx] == 0.0f ? 0.0f : 1.0f / dropout_mask[idx];
}
