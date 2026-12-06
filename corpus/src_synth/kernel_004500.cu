// task: Odd-Even Transposition sort `float2` vectors by second component (N=2048)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   arr - array of float2 vectors to be sorted, n - number of elements in the array
// bounds: n must be a power of 2 and less than or equal to 2048
// launch: grid size should be (n/256, 1), block size should be (256, 1)
extern "C" __global__ void kernel_entry(float2* arr, int n) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int i = bid * blockDim.x + tid;

    if (i >= n / 2) return;

    float2 tmp;
    bool swapped;

    __shared__ float2 shared[16];

    for (int step = 0; step < n / 256; ++step) {
        int idx = i * 2 + step * blockDim.x * 2;
        if (idx < n - 1) {
            if (arr[idx].y > arr[idx + 1].y) {
                tmp = arr[idx];
                arr[idx] = arr[idx + 1];
                arr[idx + 1] = tmp;
                swapped = true;
            } else {
                swapped = false;
            }
        }

        __syncthreads();

        if (tid < 8) {
            shared[tid * 2] = arr[idx];
            shared[tid * 2 + 1] = arr[idx + blockDim.x / 4];
        }
        __syncthreads();

        if (tid < 4) {
            shared[tid * 4] = shared[tid * 2];
            shared[tid * 4 + 2] = shared[tid * 2 + 1];
        }
        __syncthreads();

        if (tid < 2) {
            shared[tid * 8] = shared[tid * 4];
        }

        if (tid == 0 && swapped) {
            arr[idx] = shared[0];
        }

        // Inject divergence
        if (tid % 2 == 0) { __syncthreads(); }
    }
}
