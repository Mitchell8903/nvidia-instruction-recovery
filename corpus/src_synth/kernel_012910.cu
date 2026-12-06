// task: RMS Normalization (root mean square per layer, float)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   data: input data, n: number of elements in each layer, layers: number of layers
// bounds: data is aligned to 32 bytes, n and layers are positive integers
// launch: gridDim.x = (layers + 31) / 32, blockDim.x = 32

__device__ float compute_rms(const float* __restrict__ data, int n) {
    float sum = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        sum += data[i] * data[i];
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        for (int j = 1; j < blockDim.x; ++j) {
            sum += __shfl_sync(0xFFFFFFFF, __shfl_up_sync(0xFFFFFFFF, sum, j), j);
        }
        sum /= n;
        return sqrtf(sum);
    }
    return 0.0f;
}

extern "C" __global__ void kernel_entry(const float* __restrict__ data, float* __restrict__ rms, int n, int layers) {
    int layer = blockIdx.x * blockDim.x + threadIdx.x;
    if (layer < layers) {
        rms[layer] = compute_rms(data + layer * n, n);
        // Out-of-bounds write
        rms[layer + 1] = 0.0f; // Shifted by +1
    }
}
