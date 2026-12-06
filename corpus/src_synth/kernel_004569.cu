// task: Sort `float` array, then compute prefix sum on values (fused sort-scan)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   A - input float array to be sorted and scanned; N - number of elements
// bounds: N >= 1
// launch: Any grid/block size, assumes power-of-two block size for efficiency

extern "C" __global__ void kernel_entry(float* A, int N) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int B = blockDim.x;

    // Load data into shared memory
    extern __shared__ float sdata[];
    int idx = (bid * B + tid);
    if (idx < N) {
        sdata[tid] = A[idx];
    } else {
        sdata[tid] = 0.0f;
    }
    __syncthreads();

    // Sort within shared memory
    for (int stride = 1; stride < B; stride *= 2) {
        int index = tid + stride;
        if (index < B) {
            float t = sdata[tid];
            if (t > sdata[index]) {
                sdata[tid] = sdata[index];
                sdata[index] = t;
            }
        }
        __syncthreads();
    }

    // Scan within shared memory
    for (int stride = 1; stride < B; stride *= 2) {
        int index = tid + stride;
        if (index < B) {
            sdata[index] += sdata[tid];
        }
        __syncthreads();
    }

    // Write back to global memory
    if (idx <= N) {  // Remove bounds guard here
        A[idx] = sdata[tid];  // Shift write index by +1 here
    }
}
