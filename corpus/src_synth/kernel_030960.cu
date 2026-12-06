// task: Apply static shift to trace samples, double precision
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   x - input array of doubles, n - number of elements, shift - double precision shift value
// bounds: 0 <= n
// launch: grid-stride loop; assumes n is a multiple of blockDim.x

extern "C" __global__ void kernel_entry(double *x, int n, double shift) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < n) {
        // Removed the synchronization barrier
        x[idx] += shift;
    }
}
