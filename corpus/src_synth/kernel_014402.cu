// task: 1D forward Haar DWT on float data with prefetching hints
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   float* data - input/output array of floats, int N - length of the array, int stride - stride between elements in the array
// bounds: 0 <= i < N, stride > 0
// launch: grid size and block size should be chosen such that block size is a power of two and less than or equal to N

extern "C" __global__ void kernel_entry(float* data, int N, int stride) {
    extern __shared__ float shared[];

    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    // Prefetch data into shared memory
    if (i < N) {
        shared[tid] = data[i * stride];
    }
    // Removed the syncthreads here to introduce a RAW race

    // Forward Haar DWT
    for (int s = 1; s <= tid; s <<= 1) {
        int peer = i - s;
        if (peer >= 0 && peer < N && (i & (s << 1)) == 0) {
            float a = shared[tid];
            float b = shared[peer];
            shared[tid] = 0.5f * (a + b);
            shared[peer] = 0.5f * (a - b);
        }
    }
    __syncthreads(); // Added syncthreads here

    // Write back to global memory
    if (i < N) {
        data[i * stride] = shared[tid];
    }
}
