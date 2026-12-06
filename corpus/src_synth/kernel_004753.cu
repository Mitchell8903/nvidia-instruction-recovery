// task: Sort `float` array by their floor value (custom comparison)
// injection_type: safe

#include <cuda_runtime.h>

// args:   a - input float array to sort; n - number of elements in the array
// bounds: n > 0
// launch: grid-stride loop, block size multiple of warp size

__device__ int floor_compare(float a, float b) {
    return (int)a - (int)b;
}

extern "C" __global__ void kernel_entry(float* a, int n) {
    extern __shared__ float shared[];
    int tid = threadIdx.x + blockIdx.x * blockDim.x;
    int stride = blockDim.x * gridDim.x;

    for (int i = tid; i < n; i += stride) {
        shared[tid] = a[i];
        __syncthreads();

        for (int s = blockDim.x / 2; s > 0; s >>= 1) {
            if (tid >= s) {
                if (floor_compare(shared[tid - s], shared[tid]) > 0) {
                    float tmp = shared[tid - s];
                    shared[tid - s] = shared[tid];
                    shared[tid] = tmp;
                }
            }
            __syncthreads();
        }

        a[i] = shared[tid];
    }
}
