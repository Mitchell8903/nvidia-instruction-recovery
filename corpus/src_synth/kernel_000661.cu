// task: GMRES: Hessenberg matrix update (dense matrix operations, but within sparse context) (float)
// injection_type: divergent_thread

// args:   H: float pointer to Hessenberg matrix, n: int number of rows/columns, alpha: float, beta: float, v: float pointer to vector, w: float pointer to vector, j: int, k: int
// bounds: 0 <= i < n, 0 <= j < n, 0 <= k < n
// launch: grid-stride loop over (i)

extern "C" __global__ void kernel_entry(float* H, int n, float alpha, float beta, const float* v, const float* w, int j, int k) {
    long long i = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (i < n) {
        H[i * n + j] += alpha * v[i];
        __syncthreads();  // Introduce barrier divergence
        H[k * n + i] += beta * w[i];
    }
}
