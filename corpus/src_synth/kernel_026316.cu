// task: Estimate 1D integral of $f(x)$ and its variance using XORShift32 RNG, per-thread state, producing sum and sum-of-squares with shared memory reduction.
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const float* f,
    const int* indices,
    long long n_elements,
    unsigned int seed,
    float* sum_out,
    float* variance_out
) {
    extern __shared__ float shared_data[];

    // Thread ID and block size
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int bsz = blockDim.x;

    // Initialize shared memory
    if (tid < n_elements) {
        shared_data[tid] = f[indices[tid]];
    } else {
        shared_data[tid] = 0.0f;
    }
    __syncthreads();

    // Reduction to find sum and sum-of-squares in shared memory
    float local_sum = 0.0f;
    float local_sosq = 0.0f;
    for (int i = tid; i < n_elements; i += bsz) {
        local_sum += shared_data[i];
        local_sosq += shared_data[i] * shared_data[i];
    }

    // Shared memory reduction
    for (int s = bsz / 2; s > 0; s >>= 1) {
        __syncthreads();
        if (tid < s) {
            local_sum += __shfl_down_sync(0xFFFFFFFF, local_sum, s);
            local_sosq += __shfl_down_sync(0xFFFFFFFF, local_sosq, s);
        }
    }

    // Write results to global memory
    if (tid == 0) {
        *sum_out += local_sum;
        *variance_out += local_sosq - local_sum * local_sum / n_elements;
    }
}
