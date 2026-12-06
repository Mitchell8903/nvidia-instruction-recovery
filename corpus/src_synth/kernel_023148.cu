// task: Monte Carlo Integration for float 3D sphere volume (f(x,y,z)=1 inside sphere) with warp-level reduction using __shfl_xor_sync using Sobol quasi-random sequences
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ float sobol_sample(long long id, int dimension) {
    static const unsigned long long s = 0x9e3779b97f4a7c15ULL;
    static const unsigned long long m = 0xbf58476d1ce4e5b9ULL;
    unsigned long long hash = s * (id + dimension);
    for (int i = 0; i < 32; ++i) {
        if ((hash & 0x8000000000000000ULL) != 0) {
            hash ^= m;
            hash <<= 1;
            hash += s;
        } else {
            hash <<= 1;
        }
    }
    return float(hash) / float(0xffffffffffffffffULL);
}

__device__ float warp_reduce(float val) {
    for (int offset = warpSize / 2; offset > 32; offset /= 2) {
        val += __shfl_xor_sync(0xFFFFFFFF, val, offset, warpSize);
    }
    for (int offset = 32; offset > 1; offset >>= 1) {
        val += __shfl_xor_sync(0xFFFFFFFF, val, offset, warpSize);
    }
    return val;
}

extern "C" __global__ void kernel_entry(int num_samples, int* sample_indices, float* results) {
    unsigned long long id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= num_samples) {
        return;
    }

    int x_idx = sample_indices[id * 3 + 0];
    int y_idx = sample_indices[id * 3 + 1];
    int z_idx = sample_indices[id * 3 + 2];

    float x = sobol_sample(x_idx, 0);
    float y = sobol_sample(y_idx, 1);
    float z = sobol_sample(z_idx, 2);

    float distance_squared = x * x + y * y + z * z;
    float result = (distance_squared <= 1.0f) ? 1.0f : 0.0f;

    if (threadIdx.x < warpSize) {
        __shared__ float shared_sum[32];
        shared_sum[threadIdx.x] = result;
        __syncthreads();

        shared_sum[threadIdx.x + 1] = warp_reduce(shared_sum[threadIdx.x]); // OOB write
        if (threadIdx.x == 0) {
            atomicAdd(results + blockIdx.x, shared_sum[0]);
        }
    }
}
