// task: Compute exchange-correlation (XC) potential V_xc on a grid from density and its gradients, double.
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ float exchange_correlation(float rho) {
    // Example XC function (LDA): V_xc = -3.0 * rho + 0.5 * rho^2
    return -3.0f * rho + 0.5f * rho * rho;
}

extern "C" __global__ void kernel_entry(float* d_density, float* d_gradx, float* d_grady, float* d_gradz, float* d_Vxc, int nx, int ny, int nz) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x + (long long)blockIdx.y * blockDim.y * nx + (long long)blockIdx.z * blockDim.z * nx * ny;
    
    if (idx < (long long)nx * ny * nz) {
        float rho = d_density[idx];
        float gradx = d_gradx[idx];
        float grady = d_grady[idx];
        float gradz = d_gradz[idx];
        
        // Calculate V_xc using the XC function
        float Vxc = exchange_correlation(rho);
        
        // Store the result in global memory without atomicity
        d_Vxc[idx] = Vxc;  // WAW race introduced here
    }
}
