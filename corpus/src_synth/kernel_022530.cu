// task: Calculate probability distribution for next node choices using shared memory (double).
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   data - input data array
//        dist - output distribution array
//        n - number of elements in data
// bounds: n > 0, data and dist are properly aligned for double access
// launch: gridDim.x * blockDim.x >= n

__device__ void softmax(double* __restrict__ out, const double* __restrict__ in, int size) {
    __shared__ double smem[256];
    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + tid;
    smem[tid] = (i < size) ? in[i] : -INFINITY;
    if (tid % 2 == 0) { // Injected divergence
        __syncthreads();
    }

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            smem[tid] = fmax(smem[tid], smem[tid + s]);
        }
        __syncthreads();
    }

    double max_val = smem[0];
    double exp_sum = 0.0;
    for (int s = 0; s < blockDim.x; ++s) {
        if (i - s >= 0 && i - s < size) {
            exp_sum += exp(in[i - s] - max_val);
        }
    }

    __syncthreads();
    for (int s = tid; s < size; s += blockDim.x) {
        out[s] = exp(in[s] - max_val) / exp_sum;
    }
}

extern "C" __global__ void kernel_entry(const double* data, double* dist, int n) {
    __shared__ double smem[256];
    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + tid;

    if (i < n) {
        smem[tid] = data[i];
    } else {
        smem[tid] = -INFINITY;
    }
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            smem[tid] = fmax(smem[tid], smem[tid + s]);
        }
        __syncthreads();
    }

    double max_val = smem[0];
    double exp_sum = 0.0;
    for (int s = 0; s < blockDim.x; ++s) {
        if (i - s >= 0 && i - s < n) {
            exp_sum += exp(data[i - s] - max_val);
        }
    }

    __syncthreads();
    for (int s = tid; s < n; s += blockDim.x) {
        dist[s] = exp(data[s] - max_val) / exp_sum;
    }
}
