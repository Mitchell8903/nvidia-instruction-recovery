// task: Calculate density of states from eigenvalues (double, histogram binning with atomic adds)
// injection_type: oob_read

extern "C" __global__ void kernel_entry(double* eigenvalues, int num_eigenvalues, double bin_width, double* histogram, int histogram_size) {
    const long long global_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (global_id >= static_cast<long long>(num_eigenvalues)) {
        return;
    }

    const double eigenvalue = eigenvalues[global_id];
    const int bin_index = static_cast<int>(eigenvalue / bin_width);
    // OOB read introduced here: bin_index could be equal to histogram_size
    if (bin_index >= 0 && bin_index <= histogram_size) {
        atomicAdd(&histogram[bin_index], 1.0);
    }
}
