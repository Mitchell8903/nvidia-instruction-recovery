// task: Identify road segments with high emission rates (float)
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* emissions, float threshold, int* result) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const long long total_elements = gridDim.x * blockDim.x;

    if (idx >= total_elements) return;

    if (emissions[idx] > threshold) {
        atomicAdd(result, 1);
    }

    // Injected OOB read vulnerability
    __shared__ float temp[256];
    int tid = threadIdx.x;
    temp[tid] = emissions[tid + 1]; // Shift index by +1
}
