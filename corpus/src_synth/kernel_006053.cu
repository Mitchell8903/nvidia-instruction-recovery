// task: Batched NTT for a vector of polynomials, sharing twiddle factors in shared memory.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   polys - input/output array of polynomials, size [batch_size][poly_degree]
// bounds: batch_size > 0, poly_degree is a power of two
// launch: grid.x = batch_size, block.x = poly_degree/2

__device__ void ntt_step(float* polys, const float* twiddles, int step, int stride) {
    __shared__ float shared[256];
    
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx >= 0 && idx < gridDim.x * blockDim.x) {
        shared[threadIdx.x] = polys[idx];
        __syncthreads();
        
        int l = threadIdx.x >> step;
        int r = l ^ 1;
        float t = twiddles[l] * shared[r + stride];
        if ((threadIdx.x & (1 << step)) == 0) {
            shared[threadIdx.x] += t; // Removed atomic operation
        } else {
            shared[threadIdx.x] -= t; // Removed atomic operation
        }
        __syncthreads();
        
        polys[idx] = shared[threadIdx.x];
    }
}

extern "C" __global__ void kernel_entry(float* polys, const float* twiddles, int batch_size, int poly_degree) {
    for (int step = 0; step < poly_degree; step += 2) {
        ntt_step(polys + blockIdx.x * poly_degree, twiddles, step, poly_degree / 2);
    }
}
