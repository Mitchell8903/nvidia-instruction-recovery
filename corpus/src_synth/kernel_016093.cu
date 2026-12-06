// task: Update aerosol concentration using a simple deposition model (float).
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   conc_in [input concentration array], conc_out [output concentration array], dep_rate [deposition rate]
// bounds: conc_in and conc_out are of size N, dep_rate is a single value
// launch: gridDim.x * blockDim.x >= N

__device__ float deposition(float in, float rate) {
    return in - rate;
}

extern "C" __global__ void kernel_entry(float* conc_in, float* conc_out, float dep_rate) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    // Remove the guard to cause a WAW race
    conc_out[idx] = deposition(conc_in[idx], dep_rate);
}
