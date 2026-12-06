// task: Distance transform (int, squared Euclidean distance)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   in: input array of integers, out: output array of squared distances
// bounds: in and out arrays are of equal size
// launch: 1D grid with block size divisible by 32

__device__ float compute_distance(int a, int b) {
    return static_cast<float>((a - b) * (a - b));
}

extern "C" __global__ void kernel_entry(const int* in, float* out, int n) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) {
        return;
    }
    float min_distance = compute_distance(in[idx], 0);
    for (int i = -31; i <= 31; ++i) {
        long long j = static_cast<long long>(idx) + i;
        if (j >= 0 && j < n) {
            min_distance = fmin(min_distance, compute_distance(in[idx], in[j]));
        }
    }
    if (threadIdx.x % 2 == 0) { __syncthreads(); } // Barrier divergence
    out[idx] = min_distance;
}
