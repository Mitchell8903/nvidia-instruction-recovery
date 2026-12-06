// task: Compute N inverse transforms for SE(3) elements (double)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   inv_transforms: output buffer for inverse transforms, N: number of transforms, input_transforms: input buffer for SE(3) elements
// bounds: N > 0
// launch: gridDim.x * blockDim.x >= N
extern "C" __global__ void kernel_entry(double* inv_transforms, int N, const double* input_transforms) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        if (threadIdx.x % 2 == 0) { // Divergent condition
            __syncthreads(); // This barrier will cause divergence
        }
        inv_transforms[idx] = -input_transforms[idx];
    }
}
