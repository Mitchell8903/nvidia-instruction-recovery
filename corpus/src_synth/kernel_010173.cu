// task: Compute absolute difference (double) between simulated and target values.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   sim_val - double pointer to simulated values array
//         targ_val - double pointer to target values array
//         output - double pointer to output array
// bounds: gridDim.x * blockDim.x >= number of elements in arrays
// launch: gridDim.x * blockDim.x == number of elements in arrays

__device__ void safe_access(const double* arr, long long idx, double& value) {
    if (idx < 0 || idx > static_cast<long long>(gridDim.x) * blockDim.x - 1) { // Removed '<' to make it out-of-bounds
        value = 0.0; // or handle error appropriately
        return;
    }
    value = arr[idx];
}

extern "C" __global__ void kernel_entry(const double* sim_val, const double* targ_val, double* output) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    double sim_value;
    double targ_value;

    safe_access(sim_val, idx, sim_value);
    safe_access(targ_val, idx, targ_value);

    output[idx] = fabs(sim_value - targ_value);
}
