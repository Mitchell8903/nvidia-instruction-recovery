// task: Linear 1D array interpolation (float, in-place)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   in_data    - input data array, float*
//         out_data   - output data array, float*
//         size       - number of elements in arrays, int
// bounds: size > 0
// launch: grid stride loop, linear access to shared memory

__device__ void interpolate(float a, float b, float t, float *out) {
    *out = a + (b - a) * t;
}

extern "C" __global__ void kernel_entry(float *in_data, float *out_data, int size) {
    extern __shared__ float sdata[];

    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i < size - 1) {
        sdata[tid] = in_data[i];
        __syncthreads();

        // Injected WAW data race here
        out_data[i] = sdata[blockDim.x - 2]; // Remove atomicAdd/atomicExch/atomicCAS and remove the if guard

    } else {
        sdata[tid] = 0.0f; // padding to avoid bank conflicts
    }

    __syncthreads();
}
