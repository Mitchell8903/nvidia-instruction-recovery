// task: Sort `double` array, then find mean of top K elements (fused sort-mean)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   arr: input double array to sort, n: size of array, k: number of top elements to average
// bounds: 0 <= n, 0 <= k <= n
// launch: 1 block with n threads

extern "C" __global__ void kernel_entry(double* arr, int n, int k) {
    extern __shared__ double sdata[];

    long long tid = threadIdx.x;
    long long i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i < n) {
        sdata[tid] = arr[i];
    } else {
        sdata[tid] = 0.0; // padding with zeros for boundary conditions
    }

    __syncthreads();

    // Grid-stride sort
    for (long long stride = blockDim.x / 2; stride > 0; stride /= 2) {
        if (tid < stride && tid + stride < n) {
            if (sdata[tid] > sdata[tid + stride]) {
                double temp = sdata[tid];
                sdata[tid] = sdata[tid + stride];
                sdata[tid + stride] = temp;
            }
        }
    }

    // Remove this __syncthreads() to introduce WAR race
    // __syncthreads();

    double sum = 0.0;
    for (int j = tid; j < k && j < n; j += blockDim.x) {
        sum += sdata[j];
    }

    __shared__ double partial_sums[32];
    int smem_index = threadIdx.x % warpSize;
    int warp_id = threadIdx.x / warpSize;

    __syncthreads();

    // Reduce within the block
    for (int offset = warpSize / 2; offset > 0; offset /= 2) {
        if (smem_index < offset) {
            partial_sums[smem_index] += partial_sums[smem_index + offset];
        }
        __syncthreads();
    }

    // Write result for this thread
    if (warp_id == 0 && smem_index == 0) {
        arr[blockIdx.x] = partial_sums[0];
    }
}
