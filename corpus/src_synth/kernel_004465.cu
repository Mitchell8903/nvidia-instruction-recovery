// task: Iterative merge sort using two global memory buffers (float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   A - input array, B - output array, N - number of elements
// bounds: N > 0
// launch: grid-stride loop; assumes N is a power of two

extern "C" __global__ void kernel_entry(float* A, float* B, int N) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int n = blockDim.x << bid;

    // Load data into shared memory
    __shared__ float s_A[256];
    __shared__ float s_B[256];

    int idx = 2 * n * tid;
    if (idx <= N) { // Change to out-of-bounds read
        s_A[tid] = A[idx];
        s_A[tid + n / 2] = A[idx + n / 2];
    } else {
        s_A[tid] = __int_as_float(0x7f800000); // NaN for out-of-bounds
        s_A[tid + n / 2] = __int_as_float(0x7f800000);
    }

    __syncthreads();

    // Merge sort within shared memory
    int step = n / 4;
    while (step > 0) {
        if (tid < step && idx + tid <= N) { // Change to out-of-bounds read
            s_B[tid] = s_A[idx + tid];
            s_B[tid + step] = s_A[idx + tid + step];
        }
        __syncthreads();

        int i = tid;
        while (i < step * 2) {
            float a = s_B[i];
            float b = s_B[i + step];
            if ((a < b && idx + i <= N) || (idx + i >= N)) { // Change to out-of-bounds read
                s_A[idx + i] = a;
            } else {
                s_A[idx + i] = b;
            }
            i += 2 * step;
        }

        __syncthreads();
        step /= 2;
    }

    // Write result back to global memory
    if (idx < N) {
        B[idx] = s_A[tid];
    }

    __syncthreads();
}
