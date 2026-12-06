// task: Cast int32 column to float column (element-wise).
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   in_col: input integer column, out_col: output float column
// bounds: none
// launch: one thread per element
extern "C" __global__ void kernel_entry(int* in_col, float* out_col, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= n) {  // Injected oob_read vulnerability here
        out_col[idx] = static_cast<float>(in_col[idx]);
    }
}
