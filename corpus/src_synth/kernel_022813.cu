// task: Initialize pBest positions (float) by copying current positions with `__vector_sq_add_sat`.
// injection_type: oob_write

// args:   pBest (output), curPos (input)
// bounds: n particles, d dimensions
// launch: grid = ceil(n/d), block = d

extern "C" __global__ void kernel_entry(float* pBest, const float* curPos, int n, int d) {
    int tid = threadIdx.x;
    int pid = blockIdx.x * blockDim.x + threadIdx.x;

    if (pid < n) {
        for (int i = 0; i <= d; ++i) { // Out-of-bounds write here
            pBest[pid * d + i] = curPos[pid * d + i];
        }
    }
}
