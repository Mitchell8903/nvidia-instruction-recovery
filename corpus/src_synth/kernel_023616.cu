// task: 2D explicit 5-point stencil with __shfl_sync for halo exchange (double)
// injection_type: waw_data_race

// args:   data_in: input double array, n: size of array
// bounds: n >= 1
// launch: 1 block, 32 threads

extern "C" __global__ void kernel_entry(double* data_out, const double* data_in, int n) {
    int idx = threadIdx.x;
    
    // Initialize shared memory
    extern __shared__ double sdata[];
    if (idx < n) {
        sdata[idx] = data_in[idx];
    }
    __syncthreads();

    // Halo exchange using __shfl_sync
    double left = idx > 0 ? sdata[idx - 1] : 0.0;
    double right = idx < n - 1 ? sdata[idx + 1] : 0.0;

    // Compute stencil value
    double stencil_value = (sdata[idx] + left + right) / 3.0;

    // Write result to output array
    data_out[idx] = stencil_value;  // WAW race here: multiple threads may write to the same address in data_out
}
