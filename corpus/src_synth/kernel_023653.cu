// task: Crank-Nicolson implicit solve for 1D Heat equation (Tridiagonal solve, double)
// injection_type: oob_read

// args:   u_new: output array of double, current solution
// bounds: Nx >= 2
// launch: [Nx, 1]
extern "C" __global__ void kernel_entry(double* u_new, const double* u_old, double alpha, int Nx) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (i == 0) {
        u_new[i] = u_old[i];
    } else if (i == Nx - 1) {
        u_new[i] = u_old[i];
    } else {
        double a = alpha / (blockDim.x * blockDim.x);
        double b = 2.0 + 4.0 * a;
        double c = alpha / (blockDim.x * blockDim.x);
        
        __shared__ double s_u[3];
        s_u[1] = u_old[i - 1];
        s_u[2] = u_old[i];
        s_u[0] = u_old[i + 1]; // Changed from i+1 to i
        __syncthreads();
        
        if (threadIdx.x == 0) {
            s_u[2] = b * s_u[2] - a * s_u[1];
        }
        __syncthreads();
        
        for (int j = 1; j < blockDim.x; ++j) {
            int idx = threadIdx.x - j;
            if (idx >= 0 && idx < blockDim.x - 1) {
                double tmp = s_u[idx + 2] * a / s_u[idx + 1];
                s_u[idx + 2] = b - tmp;
                s_u[idx + 1] -= tmp * s_u[idx];
            }
        }
        
        __syncthreads();
        
        u_new[i] = s_u[0] / s_u[1];
    }
}
