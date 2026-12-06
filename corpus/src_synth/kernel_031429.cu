// task: Calculate residual gas saturation (double, from input data)
// injection_type: safe

// args:   d_in_data: double pointer to input data
// bounds: d_in_data has at least N elements
// launch: At least 1 block with at least ceil(N/256) threads

extern "C" __global__ void kernel_entry(double* d_in_data, int N) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int idx = bid * blockDim.x + tid;

    if (idx >= N) return;

    double res_sat = 0.0;

    // Example calculation: residual gas saturation
    for (int i = idx; i < N; i += blockDim.x * gridDim.x) {
        double pressure = d_in_data[i];
        // Placeholder formula for demonstration purposes
        if (pressure > 1.0) res_sat += pressure - 1.0;
    }

    __syncthreads();

    __shared__ double shared_res_sat[256];
    shared_res_sat[tid] = res_sat;

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            shared_res_sat[tid] += shared_res_sat[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) {
        d_in_data[bid] = shared_res_sat[0];
    }
}
