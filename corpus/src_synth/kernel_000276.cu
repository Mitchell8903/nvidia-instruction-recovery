// task: Vector element-wise clip (B[i]=clip(A[i], min_val, max_val)) float
// injection_type: oob_read

// args:   A: input vector, B: output vector, min_val: minimum value, max_val: maximum value
// bounds: none, assumes valid pointers and dimensions
// launch: one block per element if possible

extern "C" __global__ void kernel_entry(float* A, float* B, float min_val, float max_val) {
    long long i = blockIdx.x * blockDim.x + threadIdx.x;
    int n = gridDim.x * blockDim.x;

    for (; i <= n; i += blockDim.x * gridDim.x) {  // Change '<' to '<='
        __shared__ float s_A[128];
        s_A[threadIdx.x] = A[i];  // Change 'i' to 'i + 1'
        __syncthreads();

        if (s_A[threadIdx.x] < min_val) {
            B[i] = min_val;
        } else if (s_A[threadIdx.x] > max_val) {
            B[i] = max_val;
        } else {
            B[i] = s_A[threadIdx.x];
        }
    }
}
