// task: Generate normal doubles (mu, sigma) using CURAND generator per thread.
// injection_type: raw_data_race

#include <cuda_runtime.h>
#include <curand_kernel.h>

// args:   mu - mean of the normal distribution
//         sigma - standard deviation of the normal distribution
// bounds: none
// launch: 1D grid and block size, threads independent
extern "C" __global__ void kernel_entry(double *output, curandState *state, double mu, double sigma) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    output[idx] = mu + sigma * curand_normal_double(state); // Race here
}
