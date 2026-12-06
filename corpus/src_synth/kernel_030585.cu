// task: CEM compute error between analytic and numerical solutions (float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   analytic_sol - pointer to analytic solution data
//         numeric_sol  - pointer to numerical solution data
//         num_elements - number of elements in both arrays
// bounds: analytic_sol and numeric_sol are valid pointers, num_elements > 0
// launch: grid-stride loop, num_elements is positive

__device__ float compute_error(float analytic, float numeric) {
    return fabs(analytic - numeric);
}

extern "C" __global__ void kernel_entry(const float* analytic_sol, const float* numeric_sol, float* errors, size_t num_elements) {
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= num_elements) {  // Vulnerability: out-of-bounds read
        float error = compute_error(analytic_sol[idx], analytic_sol[idx + 1]);  // Vulnerability: out-of-bounds read
        errors[idx] = error;
    }
}
