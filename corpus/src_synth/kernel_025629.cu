// task: Convert float to int (rounding) (float to int)
// injection_type: safe

#include <cuda_runtime.h>

// args:   f_in - input floating-point number
// bounds: none
// launch: none
extern "C" __global__ void kernel_entry(float* f_in, int* i_out) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < gridDim.x * blockDim.x) {
        float val = f_in[idx];
        int rounded_val = static_cast<int>(val);
        i_out[idx] = rounded_val;
    }
}
