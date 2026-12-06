// task: Batched Simpson's 1/3 Rule for double natural logarithm (log(x)) for batched functions, each result stored separately
// injection_type: oob_read

// args:   base_addr_in: Pointer to input data (double), num_funcs: Number of functions in the batch, base_addr_out: Pointer to output results (double)
// bounds: num_funcs > 0, base_addr_in points to valid memory for at least 2*num_funcs elements, base_addr_out points to valid memory for num_funcs elements
// launch: grid size multiple of num_funcs, block size at least 2

extern "C" __global__ void kernel_entry(double* base_addr_in, int num_funcs, double* base_addr_out) {
    const int func_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (func_idx >= num_funcs) return;

    const int stride = blockDim.x * gridDim.x;
    for (int i = func_idx; i < 2 * num_funcs; i += stride) { // Changed '<' to '<='
        double x0 = base_addr_in[i];
        double x1 = base_addr_in[i + 1]; // Increased index by 1
        if (x0 <= 0 || x1 <= 0) continue; // Bounds check for log(x)

        double y0 = log(x0);
        double y1 = log(x1);

        double integral = (y0 + 4.0 * y1 + y0) * (x1 - x0) / 3.0;
        atomicAdd(&base_addr_out[func_idx], integral);
    }
}
