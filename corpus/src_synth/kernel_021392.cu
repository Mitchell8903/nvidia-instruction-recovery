// task: Update float bat velocity (V=V + (X_best-X)*f)
// injection_type: oob_write

extern "C" __global__ void kernel_entry(float* bat_vel, float X_best, float X, float f) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= blockDim.x * gridDim.x) {  // Introduce out-of-bounds write by removing the < check
        bat_vel[idx] += (X_best - X) * f;   // Write one past the allocated range
    }
}
