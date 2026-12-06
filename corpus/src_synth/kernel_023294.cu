// task: Simpson's 1/3 Rule for fixed-point (int8) UDF values from texture memory, accumulating in double
// injection_type: safe

#include <cuda_runtime.h>

// args:   udf_ptr: pointer to fixed-point UDF values in global memory
// bounds: udf_ptr is a valid pointer to at least (blockDim.x * gridDim.x) elements
// launch: requires even number of threads per block for Simpson's 1/3 rule

extern "C" __global__ void kernel_entry(const char* udf_ptr, double* result)
{
    extern __shared__ char shared[];

    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    int n = blockDim.x * gridDim.x;

    if (idx >= n) return;

    // Load data into shared memory
    shared[threadIdx.x] = udf_ptr[idx];
    __syncthreads();

    double sum = 0.0;
    for (long long i = idx; i < n; i += blockDim.x * gridDim.x)
    {
        if (i % 2 == 0 && i + 1 < n)
        {
            int udf_i = shared[i >> 3] & 0xFF;
            int udf_ip1 = shared[(i + 1) >> 3] & ((i + 1) & 7 ? 0xFF : 256);
            sum += (udf_i * 4.0 + udf_ip1 * 2.0);
        }
    }

    // Reduction
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1)
    {
        if (threadIdx.x < s) sum += shared[threadIdx.x + s];
        __syncthreads();
    }

    if (threadIdx.x == 0) atomicAdd(result, sum);
}
