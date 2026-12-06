// task: Update velocity vector using Jacobian transpose (float)
// injection_type: oob_write

// args:   vel: float* - output velocity vector, jac: float* - input Jacobian matrix, delta: float* - input displacement vector, n: int - number of elements
// bounds: vel and jac are properly aligned for float pointers; delta is properly aligned for float pointers; 0 <= i < n; 0 <= j < n
// launch: blockDim.x * blockDim.y >= n; gridDim.x * gridDim.y = 1

extern "C" __global__ void kernel_entry(float* vel, const float* jac, const float* delta, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < n) {
        float sum = 0.0f;
        for (int i = 0; i <= n; ++i) { // out-of-bounds write here
            sum += jac[idx * n + i] * delta[i];
        }
        vel[idx] = sum;
    }
}
