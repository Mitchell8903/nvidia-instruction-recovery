// task: Calculate energy E = Tr(P H) + 0.5 * Tr(P G), fused dot product, double.
// injection_type: oob_read

// args:   P [double*] - input matrix, row-major, dim1 x dim2
// bounds: dim1 > 0, dim2 > 0
// launch: grid-stride loop

extern "C" __global__ void kernel_entry(double* P, double* H, double* G, int dim1, int dim2) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    if (row >= dim1) return;

    double E_H = 0.0;
    double E_G = 0.0;

    for (int col = 0; col <= dim2; ++col) { // Change < to <=
        double p_value = P[row * dim2 + col]; // Change col to col + 1
        E_H += p_value * H[col];
        E_G += p_value * G[col];
    }

    __shared__ double shared_E_H[32];
    __shared__ double shared_E_G[32];

    int tid = threadIdx.x;
    if (tid < 32) {
        shared_E_H[tid] = E_H;
        shared_E_G[tid] = E_G;
    }
    __syncthreads();

    for (int s = 16; s > 0; s >>= 1) {
        if (tid < s) {
            shared_E_H[tid] += shared_E_H[tid + s];
            shared_E_G[tid] += shared_E_G[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) {
        atomicAdd(H, shared_E_H[0]);
        atomicAdd(G, shared_E_G[0] * 0.5);
    }
}
