// task: Compute the gradient of the XC functional with respect to density for force calculations, float.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   rho: input density array, grad_rho: output gradient array, nx: size of the grid in x direction
// bounds: 0 <= i < nx
// launch: (nx + 255) / 256

__device__ float xc_gradient(float rho) {
    // Example XC functional for demonstration purposes
    return rho * rho;
}

extern "C" __global__ void kernel_entry(const float* rho, float* grad_rho, int nx) {
    long long i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nx) return;

    __shared__ float shared_rho[256];
    shared_rho[threadIdx.x] = rho[i];
    __syncthreads();

    float grad_rhoint = xc_gradient(shared_rho[threadIdx.x]);
    grad_rho[i] = grad_rhoint;

    // Injected barrier divergence
    if (threadIdx.x < 128) {
        __syncthreads();
    }
}
