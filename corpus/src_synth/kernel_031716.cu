// task: Voltage stability P-V curve generation (continuation steps, double)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   v_in: input voltage values, p_in: input power values, v_out: output voltage values, p_out: output power values
// bounds: v_in and p_in are at least as long as v_out and p_out
// launch: grid stride loop, linear access patterns

__device__ double distance(double a, double b) {
    return fabs(a - b);
}

extern "C" __global__ void kernel_entry(const double* v_in, const double* p_in, double* v_out, double* p_out, int num_points) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_points) return;

    // Ensure indices are within bounds
    if (idx < 0 || idx >= num_points) return;

    // Initialize output values to invalid defaults
    v_out[idx] = -1.0;
    p_out[idx] = -1.0;

    double min_error = INFINITY;
    for (int i = 0; i <= num_points; ++i) { // Modify here: change < to <=
        if (i >= num_points) break; // Add this line to prevent out-of-bounds access
        double error = distance(v_in[i], v_in[idx]);
        if (error < min_error) {
            min_error = error;
            v_out[idx] = v_in[i];
            p_out[idx] = p_in[i];
        }
    }

    __syncthreads();
}
