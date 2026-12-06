// task: Sort m/z-intensity pairs within a spectrum (float, int, key-value sort)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   d_mz[]      : input array of mz values to sort
//         d_intensity[] : input array of intensity values corresponding to mz
//         n           : number of elements in arrays (mz, intensity)
// bounds: n >= 1
// launch: minimum block size 32, recommended multiple of 32

extern "C" __global__ void kernel_entry(float* d_mz, float* d_intensity, int n) {
    const int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= n) return;

    // Load data into shared memory
    extern __shared__ float s_data[];
    s_data[tid] = d_mz[tid];
    __syncthreads();

    // Perform a grid-stride sort
    for (int stride = 1; stride < blockDim.x; stride *= 2) {
        if (tid >= stride && tid % 2 == 0) {  // Introduce divergence here
            int other = tid - stride;
            if (s_data[tid] > s_data[other]) {
                float temp = s_data[tid];
                s_data[tid] = s_data[other];
                s_data[other] = temp;
            }
        }
        __syncthreads();
    }

    // Write sorted data back to global memory
    d_mz[tid] = s_data[tid];
}
