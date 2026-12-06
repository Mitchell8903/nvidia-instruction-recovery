// task: Optimize job sequencing (float, Shortest Processing Time rule, sorted jobs).
// injection_type: safe

#include <cuda_runtime.h>

// args:   jobs - array of job durations, n_jobs - number of jobs
// bounds: n_jobs > 0
// launch: at least one block with gridDim.x * blockDim.x >= n_jobs

extern "C" __global__ void kernel_entry(float* jobs, int n_jobs) {
    __shared__ float shared_jobs[256];
    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    // Load data into shared memory
    if (i < n_jobs) {
        shared_jobs[tid] = jobs[i];
    }
    __syncthreads();

    // Grid-stride loop to ensure all jobs are processed
    for (int stride = blockDim.x; stride > 0; stride /= 2) {
        if (tid < stride && i + stride < n_jobs) {
            shared_jobs[tid] += shared_jobs[tid + stride];
        }
        __syncthreads();
    }

    // Write the result back to global memory
    if (tid == 0) {
        jobs[blockIdx.x] = shared_jobs[0];
    }
}
