// task: PageRank for time-varying graphs (float ranks)
// injection_type: safe

// args:   r_out: output rank array, r_in: input rank array, M: adjacency matrix, n: number of nodes, damp: damping factor
// bounds: 0 <= r_out[i], r_in[i] < 1 for all i; 0 <= M[i][j] <= 1 for all i,j; 0 < n <= 1024; 0.85 <= damp <= 0.95
// launch: (n/32, 32) or any grid/block size that fits within the device limits

extern "C" __global__ void kernel_entry(float* r_out, const float* r_in, const float* M, int n, float damp) {
    extern __shared__ float s_r[]; // shared memory for storing ranks of nodes in the current block
    int tid = threadIdx.x;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < n) {
        s_r[tid] = r_in[idx];
    }
    __syncthreads();

    float new_rank = (1 - damp) / n; // base rank
    for (int i = 0; i < n; ++i) {
        int row_start = i * n;
        if (M[row_start + idx]) { // check if there is an edge from node i to node idx
            new_rank += damp * s_r[i] / n;
        }
    }

    __syncthreads();
    if (idx < n) {
        r_out[idx] = new_rank;
    }
}
