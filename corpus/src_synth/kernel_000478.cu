// task: Vector AXPY (Y[i]=alpha*X[i]+Y[i]) with complex X and Y float
// injection_type: oob_read

extern "C" __global__ void kernel_entry(float alpha, const float* X, float* Y, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= N) { // Change from idx >= N to idx <= N
        Y[idx] = alpha * X[idx] + Y[idx];
    }
}
