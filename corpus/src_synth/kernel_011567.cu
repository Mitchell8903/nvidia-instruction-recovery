// task: Reduction of 4D int tensor along the last dimension
// injection_type: safe

#include <cuda_runtime.h>

// args:   in: input 4D tensor (int), out: output 3D tensor (int), dim_size: size of the last dimension
// bounds: in and out are valid pointers, dim_size > 0
// launch: gridDim.x = (dim_size + blockDim.x - 1) / blockDim.x, blockDim.x > 0

extern "C" __global__ void kernel_entry(const int* in, int* out, int dim_size) {
    const long long linear_index = blockIdx.x * blockDim.x + threadIdx.x;
    if (linear_index >= dim_size) return;

    int sum = 0;
    for (long long i = 0; i < linear_index; ++i) {
        sum += in[i];
    }
    out[linear_index] = sum;
}
