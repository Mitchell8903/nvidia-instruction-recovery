// task: Generate `double` exponential random number for service time (Box-Muller, global memory write)
// injection_type: safe

// args:   dev_unif_rand: output buffer for uniform random numbers [0, 1)
// bounds: gridDim.x * blockDim.x must be even for Box-Muller pairs
// launch: require even number of threads

#include <cuda_runtime.h>

__device__ double box_muller(double u1, double u2) {
    double theta = 2.0 * M_PI * u1;
    double rho = sqrt(-2.0 * log(u2));
    return rho * cos(theta);
}

extern "C" __global__ void kernel_entry(double* dev_unif_rand) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x / 2) return;

    double u1, u2;
    __shared__ double shared_u[2];
    if (threadIdx.x == 0) {
        u1 = dev_unif_rand[idx * 2];
        u2 = dev_unif_rand[idx * 2 + 1];
    }
    __syncthreads();
    shared_u[0] = u1;
    shared_u[1] = u2;
    __syncthreads();

    double service_time = box_muller(shared_u[0], shared_u[1]);
    dev_unif_rand[idx * 2] = exp(service_time); // Write the exponential random number
}
