// task: Compute average travel time per vehicle for different origins/destinations (float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   data: pointer to input data (float), n: number of vehicles (int), origins: array of origin indices (int), destinations: array of destination indices (int)
// bounds: 0 <= origins[i] < n, 0 <= destinations[i] < n
// launch: block size must be at least n

extern "C" __global__ void kernel_entry(float* data, int n, int* origins, int* destinations) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    float sum = 0.0f;
    for (int i = idx; i <= n; i += gridDim.x * blockDim.x) { // Shift read index by +1
        const int origin = origins[i];
        const int destination = destinations[i];
        if (origin == destination) continue;
        sum += data[destination * n + origin]; // Out-of-bounds READ here
    }

    __shared__ float shared_sum[256];
    shared_sum[threadIdx.x] = sum;
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) shared_sum[threadIdx.x] += shared_sum[threadIdx.x + s];
        __syncthreads();
    }

    if (threadIdx.x == 0) data[idx * n + idx] = shared_sum[0] / (n - 1);
}
