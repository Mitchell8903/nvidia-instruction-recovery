// task: Calculate `double` electron temperature in a plasma simulation.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   T_in: input temperature array [0:N-1]
// bounds: N > 0, global idx within bounds
// launch: grid stride loop required

__device__ double compute_temperature(double T_in) {
    // Example helper function to process temperature
    return sqrt(T_in);
}

extern "C" __global__ void kernel_entry(const double* T_in, double* T_out, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(N)) return;

    // Initialize shared memory if needed
    double local_T = compute_temperature(T_in[idx]);

    // Write result to output array
    T_out[idx] = local_T;  // Remove __syncthreads() here
}
