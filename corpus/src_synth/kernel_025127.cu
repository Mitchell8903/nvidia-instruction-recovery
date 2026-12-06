// task: Mean Shift: Shift double precision points by their mean shift vectors
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   points - input double precision points, dim - dimension of each point, num_points - number of points, shifts - mean shift vectors, output - output shifted points
// bounds: points and shifts are allocated with enough space for num_points * dim elements, output is pre-allocated
// launch: grid-stride loop over all points

extern "C" __global__ void kernel_entry(double* points, int dim, int num_points, double* shifts, double* output) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(num_points)) return;

    for (int i = 0; i < dim; ++i) {
        if (threadIdx.x % 2 == 0) { // Divergent branch
            __syncthreads();
        }
        output[idx * dim + i] = points[idx * dim + i] + shifts[idx * dim + i];
    }
}
