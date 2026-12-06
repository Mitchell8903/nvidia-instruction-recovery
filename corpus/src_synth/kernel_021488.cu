// task: Calculate logarithmic spiral parameter `t` for moth movement (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   r - radius of the logarithmic spiral (float)
// bounds: r > 0
// launch: grid-stride loop over t, block size < 256

extern "C" __global__ void kernel_entry(float* t, float r, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    float theta = 0.1f * idx; // Example angular step
    t[idx] = r / cos(theta); // Removed atomicAdd to introduce WAW race
}
