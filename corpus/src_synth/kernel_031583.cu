// task: Trapezoidal implicit method iteration (solve for x_new, double, fixed-point)
// injection_type: waw_data_race

extern "C" __global__ void kernel_entry(double* x_new, const double* x_old, double h, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        double term1 = x_old[idx - 1] / 2.0;
        double term2 = x_old[idx] / 1.0;
        double term3 = x_old[idx + 1] / 2.0;
        // WAW data race introduced: plain write instead of atomic operation
        x_new[idx] = h * (term1 + term2 + term3); // removed atomicAdd
    }
}
