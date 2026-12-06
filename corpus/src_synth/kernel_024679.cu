// task: Perform feature hashing for sparse high-dimensional features (int input, float output).
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   in_data: Input data as an array of integers.
// bounds: gridDim.x * blockDim.x * sizeof(int) <= allocated memory
// launch: Launch with gridDim.x = ceil(num_ints / blockDim.x)

extern "C" __global__ void kernel_entry(const int* in_data, float* out_data, int num_ints)
{
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_ints) return;

    // Perform feature hashing
    const int hash_value = in_data[idx];
    const float output_value = static_cast<float>(hash_value);

    // Removed __syncthreads()
    out_data[idx] = output_value; // Race condition here
}
