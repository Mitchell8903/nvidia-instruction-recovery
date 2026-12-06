// task: Compute temporal gradient (double, I_t = I_2 - I_1)
// injection_type: waw_data_race

extern "C" __global__ void kernel_entry(double* I1, double* I2, double* I_t, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        const long long idx = static_cast<long long>(y) * width + x;
        I_t[idx] = I2[idx]; // WAW race here: multiple threads write to the same address without coordination
        I_t[idx] -= I1[idx];
    }
}
