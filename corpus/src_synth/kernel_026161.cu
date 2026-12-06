// task: Propose new values for parameters using preconditioned HMC (double, inverse metric tensor)
// injection_type: oob_read

extern "C" __global__ void kernel_entry(double* x, double* v, double* inv_metric, double step_size, int dim) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < dim) {
        // Compute the force
        double F = 0.0;
        for (int i = 0; i <= dim; ++i) { // Out-of-bounds read here
            double inv_metric_i_idx = inv_metric[i * dim + idx];
            F += v[i] * inv_metric_i_idx;
        }

        // Update momentum
        v[idx] -= step_size * F;

        // Update position
        x[idx] += step_size * v[idx];
    }
}
