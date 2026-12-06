// task: Compute desirability for a single ant-node pair (eta^beta * tau^alpha) (double).
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   eta: double pointer to node eta values, beta: double beta value
// bounds: none
// launch: grid-stride loop over all elements in eta, single block
extern "C" __global__ void kernel_entry(double* eta, double beta, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n && threadIdx.x % 2 == 0) { // Injected barrier divergence
        eta[idx] *= pow(eta[idx], beta);
    }
    __syncthreads(); // Barrier that causes divergence
}
