// task: Filter float column by range (val > L AND val < R).
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   A - input array of floats, N - number of elements in A, L - lower bound, R - upper bound
// bounds: N >= 0, A is allocated with at least N elements
// launch: 1D grid, linear block mapping

extern "C" __global__ void kernel_entry(float* A, int N, float L, float R) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < N) {
        if (A[idx] > L && A[idx] < R) {
            // Perform desired operation here, e.g., write to output array
            A[0] = 1.0f; // Introduce WAW data race by writing to the same address without coordination
        }
    }
}
