// task: Update GRU hidden state (h_t = (1 - z_t) * h_{t-1} + z_t * h~_t) for double.
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ double sigmoid(double x) {
    return 1.0 / (1.0 + exp(-x));
}

extern "C" __global__ void kernel_entry(
    const double* z_t,   // [n]: forget gate values
    const double* h_t,   // [n]: candidate hidden state values
    const double* h_tm1, // [n]: previous hidden state values
    double* h_t_out,     // [n]: output hidden state values
    int n                // number of elements in the batch
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= n) return;

    double z_t_val = z_t[idx];
    double h_t_val = h_t[idx];
    double h_tm1_val = h_tm1[idx];

    double h_t_out_val = (1.0 - sigmoid(z_t_val)) * h_tm1_val + sigmoid(z_t_val) * h_t_val;
    
    // Injected WAW data race vulnerability
    h_t_out[idx] = h_t_out_val;  // Removed atomicAdd
}
