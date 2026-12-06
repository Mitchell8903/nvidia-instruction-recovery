// task: Compute stress test scenarios (float) by applying shock factors from constant memory to parameters.
// injection_type: waw_data_race

// args:   p_params: float*, params to be updated
//         p_shock_factors: const float*, shock factors to apply
//         num_params: int, number of parameters to update
// bounds: 0 <= index < num_params for all accesses
// launch: gridDim.x * blockDim.x >= num_params

extern "C" __global__ void kernel_entry(float* p_params, const float* p_shock_factors, int num_params) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_params) {
        // Bounds check for global memory access
        __syncthreads();
        p_params[idx] = p_shock_factors[idx];  // Removed atomicAdd and replaced with non-atomic write
        __syncthreads();
    }
}
