// task: Degree calculation storing results in half array
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   float* degrees, float* radians, int n
// bounds: n > 0
// launch: threads >= n

extern "C" __global__ void kernel_entry(float* degrees, float* radians, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n && threadIdx.x % 2 == 0) { // Introduce divergence
        degrees[idx] = radians[idx] * 180.0f / 3.141592653589793f;
        __syncthreads(); // Barrier inside divergent branch
    }
}
