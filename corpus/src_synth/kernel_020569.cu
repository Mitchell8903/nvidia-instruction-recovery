// task: Compute spin density (rho_alpha - rho_beta) on a grid for unrestricted calculations, double.
// injection_type: oob_read

extern "C" __global__ void kernel_entry(double* rho_alpha, double* rho_beta, double* output, int size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx <= size) {  // Change this line from "<" to "<="
        output[idx] = rho_alpha[idx] - rho_beta[idx];
    }
}
