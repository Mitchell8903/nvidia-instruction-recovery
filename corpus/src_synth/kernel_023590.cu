// task: 3D explicit 7-point stencil for Heat equation using shared memory (double)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   T* output: pointer to output array where results will be stored
//        T* input: pointer to input array containing initial conditions
//        int N: size of the 1D grid
// bounds: N >= 7, must be divisible by block size
// launch: (N / blockDim.x) threads per block

extern "C" __global__ void kernel_entry(double *output, const double *input, int N) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < 7 || idx >= N - 7) return; // Boundary conditions

    extern __shared__ double s_data[];
    double *s_in = s_data;
    double *s_out = s_data + 1;

    // Load data into shared memory
    s_in[threadIdx.x] = input[idx];
    if (threadIdx.x == 0) {
        s_in[-1] = input[idx - 1];
        s_in[N] = input[idx + N - 7];
    }
    
    // Compute stencil operation in shared memory
    s_out[threadIdx.x] = (
        0.1 * s_in[threadIdx.x - 1] +
        0.2 * s_in[threadIdx.x] +
        0.3 * s_in[threadIdx.x + 1]
    );

    // Write result back to global memory
    output[idx] = s_out[threadIdx.x];
}
