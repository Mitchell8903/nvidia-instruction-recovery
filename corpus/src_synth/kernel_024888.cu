// task: Compute RMSE for `int8` quantized model using `double` accumulation.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   pred (predicted values), true (true values), num_elements (number of elements)
// bounds: pred and true are valid pointers to at least num_elements int8_t values each.
// launch: grid-stride loop, requires num_elements to be positive

extern "C" __global__ void kernel_entry(const int8_t* pred, const int8_t* true_vals, double* result, int num_elements) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_elements) return;

    // Convert int8 to double for accumulation
    double pred_double = static_cast<double>(pred[idx]);
    double true_double = static_cast<double>(true_vals[idx]);

    // Accumulate the squared difference
    extern __shared__ double shared_sq_diff[];
    long long shared_idx = threadIdx.x;
    if (shared_idx < 1) {
        shared_sq_diff[0] = 0.0;
    }
    __syncthreads();

    shared_sq_diff[shared_idx] = (pred_double - true_double) * (pred_double - true_double);
    __syncthreads();

    // Reduce the shared memory to a single value
    for (long long s = blockDim.x / 2; s > 0; s >>= 1) {
        if (shared_idx < s) {
            shared_sq_diff[shared_idx] += shared_sq_diff[shared_idx + s];
        }
        __syncthreads();
    }

    // Write the result to global memory
    if (threadIdx.x == 0) {
        atomicAdd(result, shared_sq_diff[0]);
    }
}
