// task: Normal random number generation to fill float vector (Box-Muller)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   inOut - pointer to output float vector, n - size of the vector
// bounds: n > 0
// launch: 1 block, n/2 threads
extern "C" __global__ void kernel_entry(float* inOut, int n) {
    const int tid = threadIdx.x;
    if (tid >= n / 2) return;

    if (tid % 2 == 0) {  // Introduce barrier divergence
        __syncthreads();
    }

    const float u1 = inOut[tid * 2];
    const float u2 = inOut[tid * 2 + 1];

    const float r = sqrtf(-2.0f * logf(u1));
    const float theta = 2.0f * M_PI * u2;
    const float norm = r * cosf(theta);
    const float norm2 = r * sinf(theta);

    inOut[tid] = norm;
    inOut[tid + n / 2] = norm2;
}
