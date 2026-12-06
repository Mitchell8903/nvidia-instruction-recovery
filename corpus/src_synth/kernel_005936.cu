// task: Batched point addition (P+Q) on Montgomery curve (e.g., Curve25519), differential addition.
// injection_type: raw_data_race

// args:   P[0-7] - coordinates of point P; Q[0-7] - coordinates of point Q; R[0-7] - output point R
// bounds: P and Q are valid points on the Montgomery curve, R is allocated to hold the result
// launch: One block per batch of 8 points, with each thread performing a single addition

__device__ void montgomeryAdd(char *P, char *Q, char *R) {
    // Shared memory for intermediate calculations
    __shared__ char s_P[8];
    __shared__ char s_Q[8];

    // Load P and Q into shared memory
    int tid = threadIdx.x;
    s_P[tid] = P[tid];
    s_Q[tid] = Q[tid];
    // Removed the syncthreads here to create a RAW race

    // Perform the Montgomery addition
    for (int i = 0; i < 8; ++i) {
        R[i] = s_P[i] + s_Q[i]; // Race condition: read before write is completed
    }
}

extern "C" __global__ void kernel_entry(char *P, char *Q, char *R) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < 8) {
        montgomeryAdd(P + idx * 8, Q + idx * 8, R + idx * 8);
    }
}
