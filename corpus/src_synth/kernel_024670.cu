// task: Constant memory storage for small weight vector w in Xw multiplication (double).
// injection_type: raw_data_race

extern "C" __global__ void kernel_entry(double* d_in, double* d_out, const double* w, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < n) {
        double sum = 0.0;
        for (int i = 0; i < n; ++i) {
            sum += d_in[idx * n + i] * w[i];
        }
        __syncthreads(); // Remove this barrier
        d_out[idx] = sum;
    }
}
