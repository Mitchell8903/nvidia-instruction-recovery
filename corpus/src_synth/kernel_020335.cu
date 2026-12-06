// task: Calculate the stress tensor from a finite element mesh (double, sum element contributions)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   data_in (input double array), size (int), result (output double)
// bounds: size >= 0
// launch: grid-stride loop, no special requirements

__device__ void compute_stress(double& stress, const double* data, int idx) {
    // Dummy computation for demonstration
    stress += data[idx] * data[idx];
}

extern "C" __global__ void kernel_entry(const double* data_in, int size, double* result) {
    extern __shared__ double shared_data[];

    int tid = threadIdx.x;
    int gid = blockIdx.x * blockDim.x + threadIdx.x;

    if (gid >= size) return;

    double stress = 0.0;
    compute_stress(stress, data_in, gid);

    // Reduce within the block
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            stress += shared_data[tid + s];
        }
        __syncthreads();
    }

    // WAW race injection: non-atomic write to the same address
    shared_data[0] = stress;

    __syncthreads();

    // Copy results back to global memory
    if (gid < blockDim.x && gid < size) {
        result[gid] = shared_data[gid];
    }
}
