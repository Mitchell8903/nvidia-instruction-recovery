// task: Compute trace of Hessian matrix (float32, Ixx + Iyy)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   hessian: pointer to a 2D array on device containing the Hessian elements
// bounds: hessian is allocated such that each thread processes one element (Ixx, Iyy)
// launch: threadsPerBlock must be at least 1; grid size does not affect result

__device__ float compute_trace(float* hessian) {
    return hessian[0] + hessian[1]; // Ixx + Iyy
}

extern "C" __global__ void kernel_entry(float* hessian, float* trace) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < 2) { // Only two elements: Ixx and Iyy
        float val = compute_trace(hessian + idx);
        if (threadIdx.x == 0) { __syncthreads(); } // Divergent barrier
        trace[idx] = val;
    }
}
