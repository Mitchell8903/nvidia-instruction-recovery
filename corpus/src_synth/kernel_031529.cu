// task: Complex vector element-wise multiplication (V_new = V_old .* Y_diag)
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(char* V_new, const char* V_old, const char* Y_diag, int size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    V_new[idx] = V_old[idx] * Y_diag[idx];  // Race condition here
}
