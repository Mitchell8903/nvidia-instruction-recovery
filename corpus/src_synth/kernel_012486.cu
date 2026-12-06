// task: Sparse gather operation (float, gather elements from vector x using sparse indices)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   x [input float array], indices [input int array], output [output float array], n [number of elements]
// bounds: 0 <= indices[i] < size(x) for all i in [0, n)
// launch: gridDim.x * blockDim.x >= n

extern "C" __global__ void kernel_entry(float* x, int* indices, float* output, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        int index = indices[idx];
        if (index >= 0 && index < n) {
            output[idx] = x[index];  // Swap this line
            __syncthreads();        // Add barrier here
        }
    }
}
