// task: Compute `double` pressure tensor for anisotropic stress.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   p_out - output pressure tensor, s_in - input stress tensor, n - number of elements
// bounds: p_out must be allocated with at least 9*blockDim.x*gridDim.x * sizeof(double)
// launch: gridDim.x * blockDim.x should equal the number of elements

__device__ void calculatePressureTensor(double* p_out, const double* s_in, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        // Example calculation for pressure tensor (simplified)
        p_out[0] = s_in[idx];
        p_out[1] = s_in[idx];
        p_out[2] = s_in[idx];
        p_out[3] = s_in[idx];
        p_out[4] = s_in[idx];
        p_out[5] = s_in[idx];
        p_out[6] = s_in[idx];
        p_out[7] = s_in[idx];
        p_out[8] = s_in[idx];
    }
}

extern "C" __global__ void kernel_entry(double* p_out, const double* s_in, int n) {
    calculatePressureTensor(p_out, s_in, n);
}
