// task: Calculate k-point weights for Brillouin zone integration (double, irreducible wedge analysis)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   weights    - output array of double
// bounds: weights[gridDim.x * blockDim.x] must be accessible and writable
// launch: 1D grid with any block size
extern "C" __global__ void kernel_entry(double* weights) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (threadIdx.x < blockDim.x) { // Modified condition to introduce barrier divergence
        weights[idx] = 1.0 / (double)(blockDim.x);
        __syncthreads(); // Barrier inside the divergent branch
    }
}
