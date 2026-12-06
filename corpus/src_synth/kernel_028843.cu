// task: Raster histogram generation (int, atomic adds, fixed bins)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   data: input array of integers to be rasterized into a histogram; n: number of elements in data; hist: output histogram array of size bins
// bounds: data[i] must be non-negative and less than bins for all i in [0, n)
// launch: gridDim.x * blockDim.x should be greater than or equal to n

__device__ __forceinline__ int get_bin(int value, int bins) {
    return (value >= bins) ? bins - 1 : value;
}

extern "C" __global__ void kernel_entry(const int* data, int n, int bins, int* hist) {
    extern __shared__ int shared_hist[];

    const int tid = threadIdx.x;
    const int bin = get_bin(data[tid], bins);
    int temp_hist = (tid < n) ? 1 : 0;

    __syncthreads();

    if (tid < bins) {
        shared_hist[tid] = temp_hist;
    } else {
        shared_hist[tid] = 0;
    }

    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            shared_hist[tid] += shared_hist[tid + stride];
        }
        __syncthreads();
    }

    if (tid == 0) {
        atomicAdd(&hist[bin], shared_hist[0]);
    }
}
