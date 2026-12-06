// task: Update `double` precision `environmental variable` based on `float` pollution events.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   double *env - pointer to environmental variable
// bounds: env is a valid pointer, no bounds checking needed for this kernel
// launch: any positive grid/block size

__device__ __forceinline__ void update_environment(double *env, float pollution) {
    // No shared memory used in this simple operation
    double new_env = *env - (double)pollution;
    if (new_env < 0.0) new_env = 0.0; // Clamp to zero
    __threadfence(); // Added fence here
    *env = new_env;
}

extern "C" __global__ void kernel_entry(double *env, float *pollution, int num_pollutions) {
    long long tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= num_pollutions) return; // Bounds check

    update_environment(env, pollution[tid]);
}
